#!/usr/bin/env python3
"""Screen cases concurrently, then verify and time every full solve serially."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time

CASE_DATA = {16: (10, 8), 32: (6, 4), 64: (4, 4)}
FAMILIES = [(nu, cy) for nu in (1, 2, 3) for cy in (1, 2)]
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


def error_factor(history):
    """Fit error reduction over the last eight valid noninitial samples."""
    samples = [z for z in history if z[0] > 0 and z[1] is not None
               and z[1] > 0 and math.isfinite(z[1])][-8:]
    if len(samples) < 4:
        return None
    xx = [z[0] for z in samples]
    yy = [math.log(z[1]) for z in samples]
    mx, my = statistics.mean(xx), statistics.mean(yy)
    denominator = sum((x - mx) ** 2 for x in xx)
    if not denominator:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xx, yy)) / denominator
    try:
        factor = math.exp(slope)
    except OverflowError:
        return None
    return factor if math.isfinite(factor) else None


class Study:
    def __init__(self, args):
        self.args = args
        self.root = args.output_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = (self.root / "records.jsonl").open("x")
        self.begin = time.monotonic()
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.rows = []
        self.selections = []
        self.cases = []
        self.stage = "setup_and_serial_baselines"
        self.status = "running"
        self.failure = None
        self.executable_hash = hashlib.sha256(args.executable.read_bytes()).hexdigest()

    def emit(self, row, folder):
        with self.lock:
            row["record_index"] = len(self.rows)
            self.rows.append(row)
            self.log.write(json.dumps(row, allow_nan=False) + "\n")
            self.log.flush()
            (folder / (row["id"] + ".json")).write_text(json.dumps(row, allow_nan=False) + "\n")
            print(f'v={row["voxels"]} phase={row["phase"]} nu={row["sweeps"]} '
                  f'{"VW"[row["cycles"] - 1]} w={row["omega"]:.2f} '
                  f'it={row["iterations"]} metric={row["metric_value"]} '
                  f'time={row["solve_s"]:.3f}s '
                  f'elapsed={time.monotonic() - self.begin:.1f}s', flush=True)

    def checkpoint(self):
        metadata = dict(
            protocol=self.args.protocol, probe_cycles=self.args.probe_cycles,
            probe_spacing_coarse=.1, probe_spacing_fine=.01,
            full_tolerance=1e-9, max_full_cycles=500,
            cases=self.args.cases, threads=1,
            screening_workers=(min(self.args.workers, len(self.args.cases))
                               if self.args.protocol == "focused" else 0),
            full_solve_workers=1, final_timing_workers=1,
            screening_ranking="fitted_error_factor",
            screening="fitted weighted error factor within each fixed cycle/sweep family; "
                      "contended probe times do not rank candidates",
            screen_cost="unit-weight serial baseline seconds per cycle / -log(factor); "
                        "diagnostic only, not an observed candidate runtime",
            timing_order="serial baselines; parallel screening barrier; serial verification and repeats",
            method="coupled paper solver; reused hierarchy; fixed physical initial guess on every full solve",
            probe_metric="weighted random-error norm; deterministic hash initial error with equal energy per population sector",
            probe_seed=1729, executable=str(self.args.executable),
            executable_sha256=self.executable_hash, run_count=len(self.rows),
            elapsed_s=time.monotonic() - self.begin,
            status=self.status, stage=self.stage, failure=self.failure)
        (self.root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (self.root / "selections.json").write_text(json.dumps(self.selections, indent=2) + "\n")

    def screen(self):
        self.stage = "screening"
        self.checkpoint()
        print(f'SCREENING: {min(self.args.workers, len(self.cases))} case workers; '
              'one solver thread each', flush=True)
        executor = ThreadPoolExecutor(max_workers=self.args.workers)
        futures = []
        try:
            futures = [executor.submit(case.screen) for case in self.cases]
            for future in as_completed(futures):
                future.result()
        except BaseException:
            self.cancelled.set()
            for case in self.cases:
                case.stop(force=True)
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        # No screening work or queued requests remain past this barrier.
        print('SCREENING COMPLETE: all full-solve checks and timing repeats are serial', flush=True)

    def run(self):
        try:
            self.checkpoint()
            for voxels in self.args.cases:
                case = Case(self, voxels)
                self.cases.append(case)
                case.start()
                case.baselines()
            if self.args.protocol == "focused":
                self.screen()
            self.stage = "serial_verification_and_timing"
            self.checkpoint()
            for case in self.cases:
                case.verify_and_time()
                self.checkpoint()
                case.stop()
            self.stage = "complete"
            self.status = "complete"
        except BaseException as exc:
            self.cancelled.set()
            self.status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.failure = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            self.cancelled.set()
            for case in self.cases:
                case.stop(force=self.status != "complete")
            self.checkpoint()
            self.log.close()
        print(f'COMPLETE {time.monotonic() - self.begin:.1f}s', flush=True)


class Case:
    def __init__(self, study, voxels):
        self.study = study
        self.voxels = voxels
        self.cap, self.initial = CASE_DATA[voxels]
        self.folder = study.root / f"v{voxels}_cap{self.cap}"
        self.folder.mkdir(exist_ok=True)
        self.proc = None
        self.stderr = None
        self.ready = None
        self.probes = {}
        self.full = {}
        self.serial = 0
        self.unit_cost = {}

    def start(self):
        env = os.environ.copy()
        env.update({key: "1" for key in THREAD_VARIABLES})
        self.stderr = (self.folder / "server.log").open("w")
        self.proc = subprocess.Popen(
            [str(self.study.args.executable), str(self.voxels), str(self.cap), str(self.initial)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, env=env, bufsize=1)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"batch solver did not become ready: {self.folder / 'server.log'}")
        self.ready = json.loads(line)
        if not self.ready.get("ready"):
            raise RuntimeError(f"unexpected startup response: {self.ready}")
        (self.folder / "setup.json").write_text(json.dumps(self.ready, indent=2) + "\n")
        print("READY", self.voxels, self.ready, flush=True)

    def stop(self, force=False):
        if self.proc is not None:
            proc, self.proc = self.proc, None
            if force and proc.poll() is None:
                proc.terminate()
            try:
                proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            if self.stderr is not None:
                self.stderr.close()
            if not force and proc.returncode:
                raise RuntimeError(f"batch solver exited with {proc.returncode}: {self.folder / 'server.log'}")

    def call(self, nu, cy, weight, limit, phase, repeat=0):
        if self.study.cancelled.is_set():
            raise RuntimeError("scan cancelled")
        self.serial += 1
        ident = (f'{"error_" if phase == "probe" else ""}v{self.voxels}_n{nu}_'
                 f'{"VW"[cy - 1]}_w{weight:03d}_{phase}_{repeat}_{self.serial}')
        timeout = 300 if self.voxels == 16 else 180 if self.voxels == 32 else 90
        started = time.monotonic() - self.study.begin
        proc = self.proc
        proc.stdin.write(f"{ident} {nu} {cy} {weight} {limit} {timeout}\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"batch solver stopped: {self.folder / 'server.log'}")
        row = json.loads(line)
        if row.get("id") != ident:
            raise RuntimeError(f"unexpected response ID: {row.get('id')} != {ident}")
        row.update(voxels=self.voxels, cap=self.cap, initial=self.initial,
                   phase=phase, repeat=repeat, limit=limit,
                   setup_s=self.ready["setup_s"], states=self.ready["states"],
                   request_start_s=started, request_end_s=time.monotonic() - self.study.begin,
                   timing_isolated=phase != "probe")
        if phase == "probe":
            factor = error_factor(row["history"])
            complete = row["iterations"] == limit and not row["timedout"]
            usable = complete and factor is not None and 0 < factor < 1
            row["probe_residual_factor"] = factor
            row["screening_usable"] = usable
            row["screen_cost_per_log_reduction"] = (
                self.unit_cost[nu, cy] / -math.log(factor) if usable else None)
        self.study.emit(row, self.folder)
        return row

    def exact(self, nu, cy, weight, phase="verify"):
        key = nu, cy, weight
        if key not in self.full:
            self.full[key] = self.call(nu, cy, weight, 500, phase)
        return self.full[key]

    def baselines(self):
        # The first W solve stores the C++ reference vector for this case.
        self.exact(1, 2, 100, "baseline")
        for nu, cy in FAMILIES:
            row = self.exact(nu, cy, 100, "baseline")
            if not row["converged"]:
                raise RuntimeError(f"unit-weight baseline did not converge: {row['id']}")
            self.unit_cost[nu, cy] = row["solve_s"] / max(1, row["iterations"])

    def probe(self, nu, cy, weight):
        key = nu, cy, weight
        if key not in self.probes:
            self.probes[key] = self.call(nu, cy, weight, self.study.args.probe_cycles, "probe")
        return self.probes[key]

    def ranked(self, nu, cy, lo=50, hi=199):
        rows = [x for (n, c, w), x in self.probes.items()
                if (n, c) == (nu, cy) and lo <= w <= hi and x["screening_usable"]]
        # Compare factors only within a fixed family. Its serial baseline cost is
        # constant, so this also minimizes the calibrated cost per log reduction.
        return sorted(rows, key=lambda x: (x["probe_residual_factor"], x["omega"]))

    def screen(self):
        for weight in list(range(50, 200, 10)) + [199]:
            for nu, cy in FAMILIES:
                self.probe(nu, cy, weight)
        for nu, cy in FAMILIES:
            ranked = self.ranked(nu, cy)
            best = ranked[0] if ranked else self.probes[nu, cy, 100]
            center = round(best["omega"] * 100)
            lo, hi = max(50, center - 5), min(199, center + 5)
            for weight in range(lo, hi + 1):
                self.probe(nu, cy, weight)
            for _ in range(2):
                ranked = self.ranked(nu, cy, lo, hi)
                if not ranked:
                    break
                weight = round(ranked[0]["omega"] * 100)
                if weight == lo and lo > 50:
                    newlo = max(50, lo - 5)
                    for value in range(newlo, lo):
                        self.probe(nu, cy, value)
                    lo = newlo
                elif weight == hi and hi < 199:
                    newhi = min(199, hi + 5)
                    for value in range(hi + 1, newhi + 1):
                        self.probe(nu, cy, value)
                    hi = newhi
                else:
                    break
        (self.folder / "probe_estimates.json").write_text(
            json.dumps(list(self.probes.values()), indent=2, allow_nan=False) + "\n")
        print(f"SCREENED {self.voxels}: {len(self.probes)} probes", flush=True)

    def best_full(self, cy):
        candidates = [x for (nu, c, weight), x in self.full.items()
                      if c == cy and x["converged"]]
        if not candidates:
            raise RuntimeError(f"no converged {'VW'[cy - 1]} setting for {self.voxels} voxels")
        return min(candidates, key=lambda x: (x["solve_s"], x["sweeps"], x["omega"]))

    def verify_and_time(self):
        if self.study.args.protocol == "full":
            for weight in range(50, 200):
                for nu, cy in FAMILIES:
                    self.exact(nu, cy, weight, "full_scan")
            (self.folder / "probe_estimates.json").write_text("[]\n")
        else:
            for nu, cy in FAMILIES:
                for row in self.ranked(nu, cy)[:2]:
                    self.exact(nu, cy, round(row["omega"] * 100))
            for cy in (1, 2):
                best = self.best_full(cy)
                weight = round(best["omega"] * 100)
                for neighbor in (weight - 1, weight + 1):
                    if 50 <= neighbor <= 199:
                        self.exact(best["sweeps"], cy, neighbor, "neighbor_verify")
        for cy in (1, 2):
            best = self.best_full(cy)
            key = best["sweeps"], cy, round(best["omega"] * 100)
            timings = [best] + [self.call(*key, 500, "timing", repeat) for repeat in (1, 2)]
            if not all(row["converged"] for row in timings):
                raise RuntimeError(f"timing repeat failed: {key}, {self.voxels} voxels")
            self.study.selections.append(dict(
                voxels=self.voxels, cap=self.cap, cycle="VW"[cy - 1],
                sweeps=key[0], weight=key[2] / 100,
                iterations=[x["iterations"] for x in timings],
                median_solve_s=statistics.median(x["solve_s"] for x in timings),
                min_solve_s=min(x["solve_s"] for x in timings),
                max_solve_s=max(x["solve_s"] for x in timings),
                timing_ids=[x["id"] for x in timings]))
        tuned = next(x for x in self.study.selections
                     if x["voxels"] == self.voxels and x["cycle"] == "W")
        if (tuned["sweeps"], round(tuned["weight"] * 100)) != (1, 100):
            for repeat in (1, 2):
                self.call(1, 2, 100, 500, "baseline_timing", repeat)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=int, choices=sorted(CASE_DATA), default=[64, 32, 16])
    parser.add_argument("--protocol", choices=["focused", "full"], default="focused")
    parser.add_argument("--probe-cycles", type=int, default=12)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=1,
                        help="concurrent case-screening workers; all full solves remain serial")
    args = parser.parse_args(argv)
    args.executable = args.executable.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.executable.is_file() or not os.access(args.executable, os.X_OK):
        parser.error("--executable must name an executable batch solver")
    if args.probe_cycles < 4:
        parser.error("--probe-cycles must be at least 4")
    if len(args.cases) != len(set(args.cases)):
        parser.error("--cases must not contain duplicates")
    if (args.output_dir / "records.jsonl").exists():
        parser.error("choose a fresh output directory; existing records will not be overwritten")
    return args


def main(argv=None):
    Study(parse_args(argv)).run()


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; completed records are preserved and batch solvers stopped.", flush=True)
        raise SystemExit(130)
