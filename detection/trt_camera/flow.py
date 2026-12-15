"""Vehicle flow events. Only the consumer owns tracking state and CSV files."""
import csv
import json
import math
import os
import threading
from queue import Queue, Full

import cv2
import numpy as np

HEADER = ("vehicle_id", "spawn_time", "vehicle_type", "entry_lane", "exit_lane")


def point(box):
    return ((box[0]+box[2])/2, box[3])


class Gate:
    """Four ROI corners in order: outside edge, then inside edge."""
    def __init__(self, name, points):
        self.name = name
        self.poly = np.asarray(points, np.float32)
        if (not name or self.poly.shape != (4, 2) or not np.isfinite(self.poly).all()
                or not cv2.isContourConvex(self.poly) or cv2.contourArea(self.poly) < 25):
            raise ValueError("Invalid lane ROI: " + str(name))
        a, b, c, d = self.poly
        self.left, self.right = (a+d)/2, (b+c)/2
        self.target = (c+d)/2
        dx, dy = self.right - self.left
        unit = np.array([-dy, dx]) / math.hypot(dx, dy)
        self.normal = unit if unit @ (self.target-self.left) > 0 else -unit
        self.margin = min(3., float(self.normal @ (self.target-self.left)) * .2)

    def distance(self, p):
        return float(self.normal @ (p - self.left))

    def crossing(self, history, t, p):
        dist = self.distance(p)
        if abs(dist) <= self.margin:
            return None
        prev = history.get(self.name)
        history[self.name] = (t, p, dist)
        if prev is None or prev[2]*dist >= 0:
            return None
        t0, p0, d0 = prev
        ratio = d0 / (d0 - dist)
        hit = tuple(float(a + ratio*(b-a)) for a,b in zip(p0,p))
        if cv2.pointPolygonTest(self.poly, hit, False) < 0:
            return None
        return t0 + ratio*(t-t0), dist > 0, self.name


def load_gates(path, size):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if list(size) != cfg["size"]:
        raise ValueError("Camera resolution changed. Run --setup again.")
    gates = [Gate(k,v) for k,v in cfg["lanes"].items()]
    if not gates:
        raise ValueError("No lanes. Run --setup first.")
    return gates


def match_cost(box, other):
    x,y,r,b = box
    X,Y,R,B = other
    overlap = max(0,min(r,R)-max(x,X))*max(0,min(b,B)-max(y,Y))
    a, c = (r-x)*(b-y), (R-X)*(B-Y)
    if min(a,c) < .33*max(a,c):
        return None
    iou = overlap / (a+c-overlap)
    dist = math.hypot((x+r-X-R)/(r-x+R-X), (y+b-Y-B)/(b-y+B-Y))
    if dist > .85 and iou < .12:
        return None
    return 1-iou + .55*dist


class Track:
    def __init__(self, uid, t, box):
        self.uid, self.t, self.box = uid, t, np.asarray(box, float)
        self.velocity = np.zeros(4)
        self.history = {}
        self.entry = None
        self.done = False

    def predict(self, t):
        return self.box + self.velocity * min(t-self.t, .5)

    def update(self, t, box):
        dt = t-self.t
        if dt > 0:
            dx, dy = np.subtract(point(box), point(self.box)) / dt
            self.velocity = .4*self.velocity + .6*np.array([dx,dy,dx,dy])
        self.box, self.t = np.asarray(box, float), t


class Flow:
    def __init__(self, gates, stream, new_conf=.2, max_gap=.75):
        self.gates, self.stream = gates, stream
        self.writer = csv.writer(stream)
        self.writer.writerow(HEADER)
        stream.flush()
        self.new_conf, self.max_gap = new_conf, max_gap
        self.tracks, self.exits = {}, {}
        self.next_id = 1

    def frame(self, t, hits):
        self.tracks = {k:v for k,v in self.tracks.items() if t-v.t <= self.max_gap}
        available = set(self.tracks)
        # Two-stage association: weak detections can continue an existing ID.
        for strong in (True, False):
            indices = {i for i,h in enumerate(hits) if (h[1] >= self.new_conf) == strong}
            candidates = []
            for uid in available:
                pred = self.tracks[uid].predict(t)
                for i in indices:
                    cost = match_cost(pred, hits[i][2])
                    if cost is not None:
                        candidates.append((cost, uid, i))
            for _, uid, i in sorted(candidates):
                if uid in available and i in indices:
                    available.remove(uid)
                    indices.remove(i)
                    self.observe(self.tracks[uid], t, hits[i])
            if strong:
                for i in sorted(indices):
                    track = Track(self.next_id, t, hits[i][2])
                    self.next_id += 1
                    self.tracks[track.uid] = track
                    self.observe(track, t, hits[i])

    def observe(self, track, t, hit):
        label, _, box = hit
        track.update(t, box)
        if track.done:
            return
        crossings = [g.crossing(track.history, t, point(box)) for g in self.gates]
        for when, inward, lane in sorted(c for c in crossings if c):
            if inward and track.entry is None:
                track.entry = lane
                self.writer.writerow((track.uid, f"{when:.4f}", label, lane, ""))
                self.stream.flush()
            elif not inward and track.entry and track.entry != lane:
                self.exits[track.uid] = lane
                track.done = True
                break


def finalize(path, exits):
    # Preserve the live entry file if finalization is interrupted.
    temp = path.with_suffix(".tmp")
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda row: (float(row["spawn_time"]), int(row["vehicle_id"])))
        with temp.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, HEADER)
            writer.writeheader()
            for row in rows:
                row["exit_lane"] = exits.get(int(row["vehicle_id"]), "")
                writer.writerow(row)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


class FlowWorker:
    def __init__(self, gates, path, new_conf, max_gap):
        self.queue = Queue(maxsize=100)
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.run, name="vehicle-flow",
                                       args=(gates, path, new_conf, max_gap))

    def run(self, gates, path, new_conf, max_gap):
        try:
            path.parent.mkdir(parents=True, exist_ok=False)
            with path.open("x", newline="", encoding="utf-8") as stream:
                flow = Flow(gates, stream, new_conf, max_gap)
                self.ready.set()
                while True:
                    packet = self.queue.get()
                    if packet is None:
                        break
                    flow.frame(*packet)
            finalize(path, flow.exits)
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready.set()

    def check(self):
        if self.error:
            raise RuntimeError(f"Vehicle flow failed: {self.error}") from self.error

    def submit(self, packet):
        while True:
            self.check()
            try:
                self.queue.put(packet, timeout=.1)
                return
            except Full:
                continue

    def __enter__(self):
        self.thread.start()
        try:
            self.ready.wait()
        except BaseException:
            self.__exit__(None,None,None)
            raise
        self.check()
        return self

    def __exit__(self, *args):
        try:
            self.submit(None)
        finally:
            self.thread.join()
        self.check()
