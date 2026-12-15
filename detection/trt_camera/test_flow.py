import csv
import tempfile
import unittest
from pathlib import Path

from flow import FlowWorker, Gate


def hit(y, x=50, conf=.8):
    return ("car", conf, (x-10,y-20,x+10,y))


class TestFlow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"session"/"vehicle_flow.csv"
        self.gates = [Gate("L1",[[20,10],[80,10],[80,30],[20,30]]),
                      Gate("L2",[[20,90],[80,90],[80,70],[20,70]])]
        self.worker = FlowWorker(self.gates,self.path,.2,.75)

    def rows(self):
        with self.path.open() as f:
            return list(csv.DictReader(f))

    def test_both_directions_weak_frames_and_jitter(self):
        with self.worker as w:
            for i,y in enumerate([10,15,20,25,21,24,30,40,50,60,70,80,90]):
                w.submit((i/10, (hit(y,35,.15 if i in (2,3) else .9),hit(100-y,65))))
        self.assertEqual([(r["entry_lane"],r["exit_lane"]) for r in self.rows()],
                         [("L1","L2"),("L2","L1")])
        self.assertEqual(float(self.rows()[0]["spawn_time"]),.2)

    def test_unknown_exit_and_interrupt(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.worker as w:
                w.submit((0.,(hit(15),)))
                w.submit((.1,(hit(25),)))
                w.submit((1.,()))
                w.submit((1.1,(hit(75),)))
                w.submit((1.2,(hit(85),)))
                raise KeyboardInterrupt
        self.assertFalse(w.thread.is_alive())
        self.assertEqual(len(self.rows()),1)
        self.assertEqual(self.rows()[0]["exit_lane"],"")

    def test_outside_and_already_inside(self):
        with self.worker as w:
            for i in range(20):
                w.submit((i/10,(hit(10+i*4,110),hit(40+i*3))))
        self.assertEqual(self.rows(),[])

    def test_write_failure(self):
        self.path.parent.mkdir()
        with self.assertRaises(RuntimeError):
            with self.worker:
                pass


if __name__ == "__main__":
    unittest.main()
