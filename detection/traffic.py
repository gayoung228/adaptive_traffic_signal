"""Per-frame tracks, interval counts and one row per observed entry."""
import csv
import math
from collections import Counter
from contextlib import ExitStack
from queue import Full, Queue
from threading import Event, Thread

import cv2
import numpy as np

FIELDS = {
    "vehicles": "timestamp frame_id vehicle_id class_id vehicle_type confidence width height world_x world_y speed acceleration lane_id waiting_time",
    "lane_traffic": "timestamp lane_id direction movement vehicle_count avg_speed avg_waiting_time max_waiting_time arrival_count departure_count occupancy",
    "vehicle_flow": "vehicle_id spawn_time vehicle_type entry_lane exit_lane route_id turn_direction initial_speed vehicle_length vehicle_width",
}


def crossed(a, b, line):
    # Finite directed line. Positive side is to the right in image coordinates.
    p, q = line
    def side(x, y, z):
        return (y[0]-x[0])*(z[1]-x[1]) - (y[1]-x[1])*(z[0]-x[0])
    return (side(p, q, a) < 0 <= side(p, q, b)
            and side(a, b, p)*side(a, b, q) <= 0)


def mean(values):
    return sum(values) / len(values) if values else None


class CsvWriter:
    """One consumer owns the files. Only scalar row values cross threads."""

    FLUSH = object()
    STOP = object()

    def __init__(self, folder):
        self.queue = Queue(maxsize=2048)
        self.ready = Event()
        self.error = None
        self.thread = Thread(target=self._run, args=(folder,), name="csv-writer")
        self.thread.start()
        try:
            self.ready.wait()
        except BaseException:
            self.close()
            raise
        self.check()

    def check(self):
        if self.error is not None:
            raise RuntimeError("CSV 저장 실패: " + str(self.error)) from self.error

    def submit(self, item):
        # Bounded backpressure, with failure checks even when the queue is full.
        while True:
            self.check()
            try:
                self.queue.put(item, timeout=0.1)
                return
            except Full:
                continue

    def close(self):
        try:
            if self.thread.is_alive():
                self.submit(self.STOP)
        finally:
            self.thread.join()
        self.check()

    def _run(self, folder):
        try:
            with ExitStack() as stack:
                folder.mkdir(parents=True, exist_ok=False)
                files = {}
                writers = {}
                for name, fields in FIELDS.items():
                    path = folder / (name + ".csv")
                    files[name] = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
                    writers[name] = csv.writer(files[name])
                    writers[name].writerow(fields.split())
                self.ready.set()
                while True:
                    item = self.queue.get()
                    if item is self.STOP:
                        return
                    if item is self.FLUSH:
                        for stream in files.values():
                            stream.flush()
                        continue
                    name, row = item
                    writers[name].writerow(
                        round(float(x), 5) if isinstance(x, (float, np.floating)) else x
                        for x in row
                    )
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready.set()


class Traffic(ExitStack):
    def __init__(self, folder, cfg, size):
        super().__init__()
        self.cfg = cfg
        if cfg and list(size) != cfg.get("size"):
            raise ValueError("영상 해상도가 config.size와 다릅니다: %s" % (size,))
        self.lanes = {}
        for lane in cfg.get("lanes", []):
            key = lane["id"]
            poly = np.asarray(lane["polygon"], np.float32)
            if not key or key in self.lanes or len(poly) < 3 or not cv2.contourArea(poly):
                raise ValueError("차선 ID 또는 다각형 오류: %s" % key)
            self.lanes[key] = dict(lane, poly=poly)
        if not self.lanes:
            self.lanes["ALL"] = {}
        self.H = None
        if cfg.get("calibration"):
            pairs = np.asarray(cfg["calibration"], np.float64)
            if pairs.ndim != 2 or pairs.shape[1] != 4 or len(pairs) < 4:
                raise ValueError("보정점 [u,v,X,Y]가 4개 이상 필요합니다.")
            self.H, _ = cv2.findHomography(pairs[:, :2], pairs[:, 2:])
            if self.H is None or not np.isfinite(self.H).all() or np.linalg.matrix_rank(self.H) < 3:
                raise ValueError("보정점 배치를 확인하세요.")
        self.metric = bool(cfg.get("estimate_footprints")) and self.H is not None
        if self.metric:
            for lane in self.lanes.values():
                if "poly" not in lane:
                    continue
                road = cv2.perspectiveTransform(lane["poly"][None], self.H)[0]
                if not cv2.isContourConvex(road):
                    raise ValueError("점유율 추정에는 볼록한 차선 다각형이 필요합니다.")
                lane["origin"] = road.min(axis=0)
                lane["scale"] = 512 / max(np.ptp(road, axis=0))
                lane["mask"] = np.zeros((514, 514), np.uint8)
                cv2.fillPoly(lane["mask"], [self.pixels(lane, road)], 1)
        self.states, self.current = {}, {}
        self.arrived, self.departed = Counter(), Counter()
        self.boundary, self.last = 1, None
        self.csv = CsvWriter(folder)
        self.callback(self.csv.close)

    def write(self, name, *row):
        self.csv.submit((name, row))

    def project(self, point):
        if self.H is None:
            return None, None
        x, y, z = self.H @ [*point, 1]
        return (float(x/z), float(y/z)) if abs(z) > 1e-8 else (None, None)

    @staticmethod
    def pixels(lane, polygon):
        return np.rint((polygon-lane["origin"])*lane["scale"]).astype(np.int32)

    def occupancy(self, lane):
        if "mask" not in lane:
            return None
        mask = np.zeros_like(lane["mask"])
        for poly in self.footprints:
            cv2.fillPoly(mask, [self.pixels(lane, poly)], 1)
        return np.count_nonzero(mask & lane["mask"]) / np.count_nonzero(lane["mask"])

    def finish_flow(self, uid, exit_lane=None):
        flow = self.states[uid].pop("flow", None)
        if flow:
            t, name, entry, speed = flow
            route = self.cfg.get("routes", {}).get(f"{entry}->{exit_lane}", {}) if exit_lane else {}
            self.write("vehicle_flow", uid, t, name, entry, exit_lane, route.get("id"),
                       route.get("turn"), speed, *self.states[uid].get("dimensions", (None, None)))

    def snapshot(self, t):
        for key, lane in self.lanes.items():
            rows = [r for r in self.current.values() if r[0] == key]
            speeds = [v for _, v, _ in rows if v is not None]
            waits = [w for _, _, w in rows if w is not None]
            self.write("lane_traffic", t, key, lane.get("direction"), lane.get("movement"),
                       len(rows), mean(speeds), mean(waits), max(waits, default=None),
                       self.arrived[key] if lane.get("entry") else None,
                       self.departed[key] if lane.get("exit") else None, self.occupancy(lane))
        self.arrived.clear()
        self.departed.clear()
        self.csv.submit(CsvWriter.FLUSH)

    def frame(self, t, frame, tracks):
        self.csv.check()
        # tracks: (id, class, label, confidence, x, y, width, height, angle)
        while self.boundary < t - 1e-7:
            self.snapshot(self.boundary)
            self.boundary += 1
        self.current = {}
        self.footprints = []
        for uid in list(self.states):
            if t - self.states[uid]["time"] > self.cfg.get("max_gap_s", 2):
                self.finish_flow(uid)
                del self.states[uid]
        for uid, cls, label, conf, x, y, w, h, angle in tracks:
            if uid in self.current:
                continue
            pt = (float(x), float(y))
            lane_id = next((k for k, l in self.lanes.items() if "poly" not in l or
                            cv2.pointPolygonTest(l["poly"], pt, False) >= 0), None)
            world = self.project(pt)
            s = self.states.setdefault(uid, {"wait": 0., "still": 0.})
            if self.metric:
                corners = cv2.boxPoints((pt, (w, h), math.degrees(angle)))
                road = cv2.perspectiveTransform(corners[None], self.H)[0]
                self.footprints.append(road)
                s["dimensions"] = sorted(cv2.minAreaRect(road)[1], reverse=True)
            speed = accel = wait = None
            if "time" in s and t > s["time"]:
                dt = t - s["time"]
                if world[0] is not None and s["world"][0] is not None:
                    speed = math.hypot(world[0]-s["world"][0], world[1]-s["world"][1]) / dt
                    if s["speed"] is not None:
                        accel = (speed - s["speed"]) / dt
                    if speed <= self.cfg.get("stop_mps", 0.5):
                        s["still"] += dt
                        if s["still"] >= self.cfg.get("stop_s", 1):
                            s["wait"] += dt if s.get("stopped") else s["still"]
                            s["stopped"] = True
                    else:
                        s.update(still=0., stopped=False)
                    wait = s["wait"]
                for gate in ("entry", "exit"):
                    for key, lane in self.lanes.items():
                        if not lane.get(gate) or not crossed(s["pt"], pt, lane[gate]):
                            continue
                        if gate == "entry" and not s.get("entered"):
                            self.arrived[key] += 1
                            s.update(entered=True, flow=(t, label, key, speed))
                        elif gate == "exit" and not s.get("exited"):
                            self.departed[key] += 1
                            self.finish_flow(uid, key)
                            s["exited"] = True
            s.update(time=t, pt=pt, world=world, speed=speed)
            self.current[uid] = (lane_id, speed, wait)
            self.write("vehicles", t, frame, uid, cls, label, conf, w, h, *world,
                       speed, accel, lane_id, wait)
        self.last = t
        if abs(t - self.boundary) <= 1e-7:
            self.snapshot(self.boundary)
            self.boundary += 1

    def __exit__(self, *args):
        try:
            for uid in self.states:
                self.finish_flow(uid)
            if self.last is not None and (self.last == 0 or self.last > self.boundary - 1 + 1e-7):
                self.snapshot(self.last)
        finally:
            super().__exit__(*args)
