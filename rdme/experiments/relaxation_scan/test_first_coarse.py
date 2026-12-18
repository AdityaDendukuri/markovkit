#!/usr/bin/env python3
"""Exercise the coarse-solve protocol, checked tolerances, and serial benchmark."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('first_coarse_benchmark', HERE / 'benchmark_first_coarse.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
FAKE = '''
import json,os,sys
print(json.dumps(dict(ready=True,coarse_comparison_protocol=1,states=100,first_coarse_states=10,setup_s=.01)),flush=True)
for line in sys.stdin:
 ident,mode,limit,timeout=line.split()
 failed=mode=='A' and bool(os.environ.get('FAIL_INNER'))
 residual=1e-5 if failed or os.environ.get('WRONG_INNER') else 1e-10
 cycles={'V':10,'W':5,'A':3}[mode]
 print(json.dumps(dict(id=ident,mode=mode,iterations=cycles,converged=not failed,timedout=False,inner_failed=failed,failure='inner failed' if failed else '',solve_s=cycles*.01,error_bound=2e-9 if os.environ.get('WRONG_FINE') else 5e-10,l1_difference=0,agreement_bound=1e-9,fingerprint=mode,first_coarse_visits=cycles,coarse_checks_s=.001,coarse_solve_s=.002,coarse_max_relative_residual=residual,coarse_targets_met=not failed,rss_bytes=1000,history=[[0,1,0],[cycles,5e-10,cycles*.01]],coarse_history=[dict(outer=1,visits=1,rhs_l1=1.,residual_l1=residual,relative=residual,target_met=not failed)])),flush=True)
'''


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.exe = self.root / 'fake'
        self.exe.write_text('#!' + sys.executable + '\n' + FAKE)
        self.exe.chmod(0o755)

    def run_benchmark(self, env=None):
        output = self.root / 'results'
        result = subprocess.run([sys.executable, str(HERE / 'benchmark_first_coarse.py'),
            '--executable', str(self.exe), '--output-dir', str(output)],
            env={**os.environ, 'PATH': str(self.root), **(env or {})},
            capture_output=True, text=True, timeout=30)
        return result, output

    def test_rotated_order_repeats_and_serial_timings(self):
        result, output = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in (output / 'records.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 30)
        for v in [64, 32, 16]:
            case = [row for row in rows if row['voxels'] == v]
            self.assertEqual([x['mode'] for x in case], list('WVWAWAVAVW'))
            self.assertEqual(case[0]['phase'], 'warmup')
            self.assertTrue(all(x['timing_isolated'] for x in case))
        self.assertTrue(all(x['request_end_s'] <= y['request_start_s'] for x, y in zip(rows, rows[1:])))
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(len(summary), 9)
        self.assertTrue(all(x['repeats'] == 3 and x['all_converged'] for x in summary))
        metadata = json.loads((output / 'metadata.json').read_text())
        self.assertEqual(metadata['status'], 'complete')
        self.assertEqual(metadata['solver_threads'], 1)

    def test_inner_failure_retained_without_speedup(self):
        result, output = self.run_benchmark({'FAIL_INNER': '1'})
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((output / 'summary.json').read_text())
        for row in summary:
            if row['mode'] == 'A':
                self.assertFalse(row['all_converged'])
                self.assertIsNone(row['median_solve_s'])
                self.assertIsNone(row['speedup_vs_W'])
                self.assertEqual(row['failures'], 'inner failed')
        self.assertFalse(json.loads((output / 'metadata.json').read_text())['all_runs_converged'])

    def test_rejects_false_coarse_success(self):
        result, output = self.run_benchmark({'WRONG_INNER': '1'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('true coarse residual target not met', result.stderr)
        self.assertEqual(json.loads((output / 'metadata.json').read_text())['status'], 'failed')

    def test_rejects_false_fine_success(self):
        result, output = self.run_benchmark({'WRONG_FINE': '1'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('fine tolerance not met', result.stderr)
        self.assertEqual(json.loads((output / 'metadata.json').read_text())['status'], 'failed')


@unittest.skipUnless(os.environ.get('FIRST_COARSE_EXE'), 'set FIRST_COARSE_EXE for numerical tests')
class SolverTests(unittest.TestCase):
    def execute(self, requests, extra=(), executable=None):
        result = subprocess.run([executable or os.environ['FIRST_COARSE_EXE'], '8', '4', '4', *extra],
            input=requests, capture_output=True, text=True, check=True, timeout=60,
            env={**os.environ, 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'VECLIB_MAXIMUM_THREADS':'1'})
        lines = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertTrue(lines[0]['ready'])
        return lines[1:]

    def test_all_modes_and_tight_inner_target(self):
        for tolerance in [1e-8, 1e-10]:
            rows = self.execute('ref W 500 30\nv V 500 30\na A 500 30\n', ['--inner-rtol', str(tolerance)])
            for row in rows:
                self.assertTrue(row['converged'])
                benchmark.validate(row, tolerance)
            accurate = rows[-1]
            self.assertTrue(accurate['coarse_targets_met'])
            self.assertEqual(len(accurate['coarse_history']), accurate['iterations'])

    def test_inner_limit_is_not_accepted(self):
        rows = self.execute('ref W 500 30\na A 500 30\n', ['--inner-rtol','1e-12','--inner-max-visits','1'])
        self.assertTrue(rows[0]['converged'])
        row = rows[1]
        self.assertFalse(row['converged'])
        self.assertTrue(row['inner_failed'])
        self.assertEqual(row['first_coarse_visits'], 1)
        self.assertFalse(row['coarse_history'][-1]['target_met'])

    @unittest.skipUnless(os.environ.get('REFERENCE_BATCH_EXE'), 'set REFERENCE_BATCH_EXE for baseline regression')
    def test_baseline_full_histories_match_original(self):
        original = self.execute('ref 1 1 2 100 500 30\nv 1 1 1 100 500 30\n', executable=os.environ['REFERENCE_BATCH_EXE'])
        monitored = self.execute('ref W 500 30\nv V 500 30\n')
        for old, new in zip(original, monitored):
            self.assertEqual(old['fingerprint'], new['fingerprint'])
            self.assertEqual(old['iterations'], new['iterations'])
            self.assertEqual([h[:2] for h in old['history']], [h[:2] for h in new['history']])


if __name__ == '__main__':
    unittest.main()
