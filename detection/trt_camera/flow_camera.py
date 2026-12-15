"""Two-thread vehicle inflow logger for the existing TensorRT camera."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import ROOT, Engine, detect
from flow import Gate, FlowWorker, load_gates

WINDOW = "Road"


def draw_gates(view, gates):
    for gate in gates:
        a, b = gate.left.astype(int).tolist(), gate.right.astype(int).tolist()
        center = ((gate.left+gate.right)/2).astype(int).tolist()
        cv2.polylines(view, [gate.poly.astype(np.int32)], True, (180,155,20), 1)
        cv2.line(view, a, b, (0,220,255), 2)
        cv2.arrowedLine(view, center, gate.target.astype(int).tolist(), (255,180,0), 2)
        cv2.putText(view, gate.name, tuple(a), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (0,255,255), 2, cv2.LINE_AA)


def setup(frame, path):
    points, gates = [], []
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x,y))
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, click)
    while True:
        view = frame.copy()
        draw_gates(view, gates)
        for i,p in enumerate(points,1):
            cv2.circle(view, p, 4, (30,170,255), -1)
            cv2.putText(view,str(i),p,0,.5,(255,255,255),1)
        if len(points) == 4:
            try:
                gates.append(Gate(f"L{len(gates)+1}",points))
            except ValueError:
                print("Invalid shape. Click four corners around the perimeter.")
            points.clear()
            continue
        for i,line in enumerate(("Click OUTSIDE edge (1,2), then INSIDE (3,4)",
                                 "U undo   S save   Q cancel   Arrow = entry")):
            cv2.putText(view,line,(8,20+20*i),0,.5,(0,0,0),3)
            cv2.putText(view,line,(8,20+20*i),0,.5,(255,255,255),1)
        cv2.imshow(WINDOW,view)
        k = cv2.waitKey(20) & 255
        if k in (ord("q"),ord("Q"),27):
            return
        if k in (ord("u"),ord("U")):
            if points:
                points.pop()
            elif gates:
                gates.pop()
        if k in (ord("s"),ord("S")) and gates and not points:
            cfg = {"size": list(frame.shape[1::-1]),
                   "lanes": {g.name:g.poly.astype(int).tolist() for g in gates}}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cfg,indent=2),encoding="utf-8")
            print("Saved:",path)
            return


def preview(cap, engine, gates, args):
    path = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f") / "vehicle_flow.csv"
    with FlowWorker(gates, path, args.new_conf, args.max_gap) as worker:
        print("CSV:",path,flush=True)
        start = None
        while True:
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok:
                raise RuntimeError("Camera disconnected")
            if frame.shape[1::-1] != args.size:
                raise RuntimeError("Camera resolution changed")
            if start is None:
                start = now
            hits = tuple(detect(frame, engine, args.conf))
            worker.submit((now-start, hits))
            draw_gates(frame,gates)
            for label,score,(l,t,r,b) in hits:
                if score < args.display_conf:
                    continue
                cv2.rectangle(frame,(l,t),(r,b),(70,255,90),2)
                cv2.putText(frame,f"{label} {score:.2f}",(l,max(18,t-5)),
                            0,.55,(70,255,90),2,cv2.LINE_AA)
            cv2.imshow(WINDOW,frame)
            if cv2.waitKey(1) & 255 in (ord("q"),ord("Q")):
                break
    print("Saved:",path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=int,default=0)
    p.add_argument("--setup",action="store_true")
    p.add_argument("--config",type=Path,default=ROOT/"lanes.json")
    p.add_argument("--output",type=Path,default=ROOT/"output")
    p.add_argument("--conf",type=float,default=.1)
    p.add_argument("--display-conf",type=float,default=.2)
    p.add_argument("--new-conf",type=float,default=.2)
    p.add_argument("--max-gap",type=float,default=.75)
    args = p.parse_args()
    if not (0 < args.conf <= min(args.display_conf,args.new_conf)
            and max(args.display_conf,args.new_conf) <= 1 and args.max_gap > 0):
        p.error("Use 0 < conf <= display-conf/new-conf <= 1 and max-gap > 0")
    if not args.setup and not args.config.is_file():
        p.error("Run python flow_camera.py --setup first")
    cap = cv2.VideoCapture(args.source)
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Cannot read camera")
        if args.setup:
            setup(frame,args.config)
            return
        args.size = frame.shape[1::-1]
        gates = load_gates(args.config,args.size)
        engine = Engine()
        try:
            preview(cap,engine,gates,args)
        finally:
            engine.close()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
