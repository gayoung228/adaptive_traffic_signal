import csv
import tempfile
import unittest
from threading import Event, current_thread
from unittest.mock import patch
from pathlib import Path

import numpy as np
if __package__:
    from .traffic import Traffic, FIELDS
else:
    from traffic import Traffic, FIELDS


def read(folder, name):
    with (folder / (name+".csv")).open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == FIELDS[name].split()
        return list(reader)


class TrafficTest(unittest.TestCase):
    def test_crossing(self):
        from ultralytics.engine.results import Results
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml
        if __package__:
            from .main import tracked
        else:
            from main import tracked
        tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
        cfg = dict(size=[100, 100], estimate_footprints=True,
                   calibration=[[0,0,0,0],[100,0,10,0],[0,100,0,10],[100,100,10,10]],
                   lanes=[dict(id="N",polygon=[[0,30],[99,30],[99,60],[0,60]],
                               entry=[[0,30],[99,30]],exit=[[0,60],[99,60]])],
                   routes={"N->N":dict(id="R", turn="straight")})
        img = np.zeros((100,100,3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"out"
            with Traffic(folder, cfg, (100,100)) as log:
                for i in range(26):
                    det = np.array([[50,20+2*i,12,24,0,.95,10]], np.float32)
                    r = Results(img, path="", names={10:"small vehicle"}, obb=det)
                    tracks = tracker.update(r.obb, img)
                    self.assertEqual(len(tracks), 1)
                    r.update(obb=tracks[:,:-1])
                    log.frame(i/10, i, tracked(r))
            stats = read(folder, "lane_traffic")
            self.assertEqual(sum(int(s["arrival_count"]) for s in stats), 1)
            self.assertEqual(sum(int(s["departure_count"]) for s in stats), 1)
            self.assertEqual(stats[0]["vehicle_count"], "1")
            self.assertTrue(0 < float(stats[0]["occupancy"]) < 1)
            flow = read(folder, "vehicle_flow")
            self.assertEqual(len(flow), 1)
            self.assertEqual(flow[0]["route_id"], "R")
            self.assertAlmostEqual(float(flow[0]["vehicle_length"]), 2.4, places=3)
            self.assertEqual(len(read(folder, "vehicles")), 26)

    def test_slow_writer_and_interrupt(self):
        started, release = Event(), Event()
        original = csv.writer
        threads = []

        def slow_writer(stream):
            writer = original(stream)

            class Slow:
                def writerow(self, row):
                    threads.append(current_thread())
                    if not isinstance(row, list) and not started.is_set():
                        started.set()
                        if not release.wait(5):
                            raise TimeoutError("detection blocked by CSV write")
                    writer.writerow(row)
            return Slow()

        with tempfile.TemporaryDirectory() as tmp, patch("csv.writer", slow_writer):
            folder = Path(tmp)/"out"
            with self.assertRaises(KeyboardInterrupt):
                with Traffic(folder, {}, (100,100)) as log:
                    try:
                        for i in range(100):
                            log.frame(i/100, i, [(1,10,"car",.9,50,30,8,20,0)])
                            if not i:
                                self.assertTrue(started.wait(2))
                        self.assertEqual(log.current[1][0], "ALL")
                    finally:
                        release.set()
                    raise KeyboardInterrupt
            self.assertEqual(set(threads), {log.csv.thread})
            self.assertFalse(log.csv.thread.is_alive())
            self.assertEqual([int(r["frame_id"]) for r in read(folder, "vehicles")],
                             list(range(100)))
            self.assertEqual(len(read(folder, "lane_traffic")), 1)

    def test_write_error_reaches_caller(self):
        with tempfile.TemporaryDirectory() as tmp, patch("csv.writer") as writer:
            writer.return_value.writerow.side_effect = [None, None, None, OSError("disk full")]
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                with Traffic(Path(tmp)/"out", {}, (100,100)) as log:
                    for i in range(3000):
                        log.frame(i/100, i, [(1,10,"car",.9,50,30,8,20,0)])
            self.assertFalse(log.csv.thread.is_alive())

    def test_no_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"out"
            with Traffic(folder, {}, (100,100)) as log:
                for i in range(3):
                    log.frame(i, i, [(1,10,"small vehicle",.9,50,30,8,20,0)])
            self.assertEqual(read(folder,"vehicles")[-1]["speed"], "")
            self.assertEqual(read(folder,"lane_traffic")[0]["vehicle_count"], "1")
            self.assertFalse(read(folder,"vehicle_flow"))


if __name__ == "__main__":
    unittest.main()
