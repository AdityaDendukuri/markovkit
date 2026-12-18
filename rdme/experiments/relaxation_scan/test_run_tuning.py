#!/usr/bin/env python3
"""Scheduling and cleanup checks; the fake batch solver needs no numerical libraries."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).with_name("run_tuning.py")
if not RUNNER.exists():
    RUNNER = Path(__file__).with_name("rdme_parallel_run_tuning.py")
spec = importlib.util.spec_from_file_location("relaxation_runner", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

FAKE_BATCH = '''#!/usr/bin/env python3
import json,math,os,sys,time
voxels,cap,initial=map(int,sys.argv[1:])
print(json.dumps(dict(ready=True,states=math.comb(voxels+cap,cap),setup_s=.001)),flush=True)
for line in sys.stdin:
 ident,nu,cy,w,limit,timeout=line.split();nu,cy,w,limit=map(int,[nu,cy,w,limit]);probe=ident.startswith('error_')
 if probe and os.environ.get('FAIL_SCREEN_CASE')==str(voxels):sys.exit(7)
 time.sleep(.003 if probe else .001)
 factor=.45+.00015*(w-125)**2
 iterations=limit if probe else 5+nu+cy
 solve_s=iterations*(.001*nu+.0001*cy+.0000001*(w-125)**2)
 history=[[i,factor**i if probe else (5e-10 if i==iterations else 10**(-i)),solve_s*i/iterations] for i in range(iterations+1)]
 print(json.dumps(dict(id=ident,sweeps=nu,cycles=cy,omega=w/100,iterations=iterations,error_bound=None if probe else 5e-10,metric_kind='weighted_random_error' if probe else 'l1_residual_bound',metric_value=history[-1][1],converged=not probe,timedout=False,solve_s=solve_s,mass=1,min_probability=0,l1_difference=0 if not probe else None,agreement_bound=1e-9 if not probe else None,rss_bytes=0,fingerprint=str(voxels*100000+nu*1000+cy*200+w),history=history)),flush=True)
'''


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.executable = self.root / "fake_batch"
        self.executable.write_text(FAKE_BATCH)
        self.executable.chmod(0o755)

    def study(self, workers, name):
        args = runner.parse_args(["--executable", str(self.executable), "--output-dir",
                                  str(self.root / name), "--workers", str(workers)])
        return runner.Study(args)

    def run_study(self, workers, name):
        study = self.study(workers, name)
        with contextlib.redirect_stdout(io.StringIO()):
            study.run()
        return study, [json.loads(z) for z in (study.root / "records.jsonl").read_text().splitlines()]

    def test_parallel_screens_and_serial_full_solves(self):
        study, rows = self.run_study(3, "parallel")
        probes = [x for x in rows if x["phase"] == "probe"]
        full = [x for x in rows if x["phase"] != "probe"]
        events = sorted([(x["request_start_s"], 1) for x in probes] +
                        [(x["request_end_s"], -1) for x in probes])
        active = maximum = 0
        for _, delta in events:
            active += delta
            maximum = max(maximum, active)
        self.assertEqual(maximum, 3)
        self.assertEqual(active, 0)
        for x in full:
            self.assertTrue(x["timing_isolated"])
            self.assertFalse(any(y["id"] != x["id"] and
                                 max(x["request_start_s"], y["request_start_s"]) <
                                 min(x["request_end_s"], y["request_end_s"])
                                 for y in rows))
        last_screen = max(x["request_end_s"] for x in probes)
        self.assertTrue(all(x["request_start_s"] >= last_screen
                            for x in full if x["phase"] != "baseline"))
        self.assertTrue(all(len(x["timing_ids"]) == 3 for x in study.selections))
        self.assertEqual(len(study.selections), 6)
        self.assertTrue(all(x.proc is None for x in study.cases))
        self.assertEqual(json.loads((study.root / "metadata.json").read_text())["status"], "complete")

    def test_worker_count_does_not_change_screened_candidates(self):
        serial, _ = self.run_study(1, "serial")
        parallel, _ = self.run_study(3, "parallel")
        for a, b in zip(serial.cases, parallel.cases):
            self.assertEqual(set(a.probes), set(b.probes))
            for family in runner.FAMILIES:
                self.assertEqual([x["omega"] for x in a.ranked(*family)[:2]],
                                 [x["omega"] for x in b.ranked(*family)[:2]])
        self.assertEqual([(x["voxels"], x["cycle"], x["sweeps"], x["weight"])
                          for x in serial.selections],
                         [(x["voxels"], x["cycle"], x["sweeps"], x["weight"])
                          for x in parallel.selections])

    def test_interruption_stops_workers_and_preserves_baselines(self):
        study = self.study(3, "interrupted")
        with patch.object(runner.Case, "screen", side_effect=KeyboardInterrupt):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    study.run()
        self.assertTrue(all(x.proc is None for x in study.cases))
        self.assertEqual(json.loads((study.root / "metadata.json").read_text())["status"], "interrupted")
        rows = [json.loads(z) for z in (study.root / "records.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 18)

    def test_failure_stops_workers_and_preserves_records(self):
        study = self.study(3, "failure")
        with patch.dict(os.environ, {"FAIL_SCREEN_CASE": "32"}):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "batch solver stopped"):
                    study.run()
        self.assertTrue(all(x.proc is None for x in study.cases))
        self.assertEqual(json.loads((study.root / "metadata.json").read_text())["status"], "failed")
        rows = [json.loads(z) for z in (study.root / "records.jsonl").read_text().splitlines()]
        self.assertGreater(len(rows), 18)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.study(3, "failure")


if __name__ == "__main__":
    unittest.main()
