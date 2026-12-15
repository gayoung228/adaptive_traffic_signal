"""Jetson USB camera preview. Press q in the Road window to quit."""
import argparse
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Engine:
    def __init__(self):
        self.lib = ct.CDLL(str(ROOT / "libroad.so"))
        self.lib.road_open.argtypes = [ct.c_char_p]
        self.lib.road_open.restype = ct.c_void_p
        self.lib.road_close.argtypes = [ct.c_void_p]
        self.lib.road_close.restype = None
        array = np.ctypeslib.ndpointer
        self.lib.road_run.argtypes = [
            ct.c_void_p,
            array(dtype=np.float32, shape=(1, 3, 384, 512), flags="C_CONTIGUOUS"),
            array(dtype=np.float32, shape=(4032, 84), flags="C_CONTIGUOUS"),
        ]
        self.lib.road_run.restype = ct.c_int
        self.output = np.empty((4032, 84), np.float32)
        self.handle = self.lib.road_open(bytes(ROOT / "road.engine"))
        if not self.handle:
            raise RuntimeError("TensorRT 엔진을 열지 못했습니다. Jetson에서 bash build.sh를 실행하세요.")

    def __call__(self, blob):
        if not self.lib.road_run(self.handle, blob, self.output):
            raise RuntimeError("TensorRT inference failed")
        return self.output

    def close(self):
        if self.handle:
            self.lib.road_close(self.handle)
            self.handle = None


def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(512/w, 384/h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (512-rw)//2, (384-rh)//2
    canvas = np.full((384, 512, 3), 114, np.uint8)
    canvas[y:y+rh, x:x+rw] = cv2.resize(frame, (rw, rh))
    return cv2.dnn.blobFromImage(canvas, 1/255., swapRB=True), (x, y, rw/w, rh/h)


def detect(frame, infer, threshold):
    blob, (x, y, sx, sy) = preprocess(frame)
    pred = infer(blob)
    scores = pred[:, 4:]
    classes = scores.argmax(axis=1)
    confidence = scores[np.arange(len(pred)), classes]
    indices = np.flatnonzero((confidence >= threshold) & np.isin(classes, list(LABELS)))
    h, w = frame.shape[:2]
    for i in indices[np.argsort(-confidence[indices])[:300]]:
        xy = (pred[i, :4] - [x, y, x, y]) / [sx, sy, sx, sy]
        if not np.isfinite(xy).all():
            continue
        l, t, r, b = np.clip(np.rint(xy), 0, [w-1,h-1,w-1,h-1]).astype(int).tolist()
        if r > l and b > t:
            yield LABELS[classes[i]], float(confidence[i]), (l, t, r, b)


def preview(cap, infer, threshold):
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("USB 카메라 프레임을 읽을 수 없습니다.")
        for label, score, (l,t,r,b) in detect(frame, infer, threshold):
            cv2.rectangle(frame, (l,t), (r,b), (70,255,90), 2)
            cv2.putText(frame, f"{label} {score:.2f}", (l, max(18,t-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70,255,90), 2, cv2.LINE_AA)
        cv2.imshow("Road", frame)
        if cv2.waitKey(1) & 0xff in (ord("q"), ord("Q")):
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1]")
    if not all((ROOT / f).is_file() for f in ("road.engine", "libroad.so")):
        parser.error("먼저 Jetson에서 bash build.sh를 실행하세요.")
    engine = Engine()
    try:
        cap = cv2.VideoCapture(args.source)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"카메라 /dev/video{args.source}를 열지 못했습니다.")
            preview(cap, engine, args.conf)
        finally:
            cap.release()
            cv2.destroyAllWindows()
    finally:
        engine.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
