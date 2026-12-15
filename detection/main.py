"""YOLO26 OBB + ByteTrack road video logger."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
if __package__:
    from .traffic import Traffic
else:
    from traffic import Traffic


def tracked(result):
    boxes = result.obb
    if boxes is None or boxes.id is None:
        return []
    # Tracked OBB rows: cx, cy, w, h, angle, track_id, conf, cls
    return [(int(uid), int(cls), result.names[int(cls)], conf, x, y, w, h, angle)
            for x, y, w, h, angle, uid, conf, cls in boxes.data.tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="camera index, video file or RTSP URL")
    p.add_argument("--model", default="yolo26n-obb.pt")
    p.add_argument("--classes", default="small-vehicle,large-vehicle")
    p.add_argument("--device", help="cpu or CUDA index such as 0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--show", action="store_true")
    p.add_argument("--fps", type=float, help="override file FPS for constant-rate footage")
    args = p.parse_args()
    from ultralytics import YOLO

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    model = YOLO(args.model, task="obb")
    names = {v.replace("-", " "): k for k, v in model.names.items()}
    labels = [x.strip().replace("-", " ") for x in args.classes.split(",")]
    if model.task != "obb" or not set(labels).issubset(names):
        p.error("OBB 모델과 클래스 이름을 확인하세요: " + str(names))
    ids = [names[x] for x in labels]
    source = int(args.source) if args.source.isdigit() else args.source
    live = isinstance(source, int) or "://" in str(source)
    cap = cv2.VideoCapture(source)
    out = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        ok, image = cap.read()
        if not ok:
            raise RuntimeError("영상 입력을 열 수 없습니다. 카메라 또는 파일 경로를 확인하세요.")
        fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
        if not live and not 0 < fps < 10000:
            p.error("영상 FPS를 확인하고 --fps 값을 지정하세요.")
        shape = image.shape[:2]
        with Traffic(out, cfg, shape[::-1]) as log:
            print("CSV:", out.resolve(), flush=True)
            start = time.monotonic()
            idx, count, last = 0, 0, -1.
            origin = max(0., cap.get(cv2.CAP_PROP_POS_MSEC)) if not live else 0.
            while ok:
                if image.shape[:2] != shape:
                    raise ValueError("영상 해상도가 변경되었습니다.")
                if live:
                    t = time.monotonic() - start
                else:
                    pts = (cap.get(cv2.CAP_PROP_POS_MSEC) - origin) / 1000.
                    t = idx / fps if args.fps or not pts > last else pts
                    if t <= last:
                        t = last + 1 / fps
                result = model.track(image, persist=True, tracker="bytetrack.yaml",
                                     classes=ids, conf=args.conf, imgsz=args.imgsz,
                                     device=args.device, verbose=False)[0]
                rows = tracked(result)
                log.frame(t, idx, rows)
                last = t
                count += len(rows)
                idx += 1
                if args.show:
                    view = result.plot()
                    for key, lane in log.lanes.items():
                        if "poly" in lane:
                            poly = lane["poly"].astype("int32")
                            cv2.polylines(view, [poly], True, (0, 210, 255), 2)
                            n = sum(r[0] == key for r in log.current.values())
                            cv2.putText(view, f"{key}: {n}", tuple(poly[0]),
                                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 210, 255), 2)
                        for gate, color in (("entry", (0,255,0)), ("exit", (0,0,255))):
                            if lane.get(gate):
                                a, b = lane[gate]
                                cv2.arrowedLine(view, tuple(a), tuple(b), color, 2)
                    cv2.imshow("Road", view)
                    if cv2.waitKey(1) & 255 in (27, ord("q")):
                        break
                ok, image = cap.read()
            print(f"{idx} frames, {count} tracked observations")
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
