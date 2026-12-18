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
SYMMETRIC_PAIRS = [(1, 1), (2, 2), (3, 3)]
ASYMMETRIC_PAIRS = [(pre, post) for pre in range(4) for post in range(4) if pre + post]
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
        pairs = ASYMMETRIC_PAIRS if args.sweep_grid == "asymmetric" else SYMMETRIC_PAIRS
        self.families = [(pre, post, cy) for pre, post in pairs for cy in (1, 2)]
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
            print(f'v={row["voxels"]} phase={row["phase"]} sweeps=({row["pre_sweeps"]},{row["post_sweeps"]}) '
                  f'{"VW"[row["cycles"] - 1]} w={row["omega"]:.2f} '
                  f'it={row["iterations"]} metric={row["metric_value"]} '
                  f'time={row["solve_s"]:.3f}s '
                  f'elapsed={time.monotonic() - self.begin:.1f}s', flush=True)

    def checkpoint(self):
        metadata = dict(
            protocol=self.args.protocol, sweep_grid=self.args.sweep_grid,
            sweep_pairs=sorted({(pre, post) for pre, post, cy in self.families}),
            tune_pairs_per_cycle=self.args.tune_pairs, grid_repeats=self.args.grid_repeats,
            probe_cycles=self.args.probe_cycles,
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
                        "diagnostic only when a converged baseline is available; not an observed candidate runtime",
            timing_order=("serial references; parallel grid probes; serial unit-weight grid; "
                          "parallel damping screening; serial verification and repeats"
                          if self.args.sweep_grid == "asymmetric" else
                          "serial baselines; parallel screening barrier; serial verification and repeats"),
            method="coupled paper solver; reused hierarchy; fixed physical initial guess on every full solve",
            probe_metric="weighted random-error norm; deterministic hash initial error with equal energy per population sector",
            probe_seed=1729, executable=str(self.args.executable),
            executable_sha256=self.executable_hash, run_count=len(self.rows),
            elapsed_s=time.monotonic() - self.begin,
            status=self.status, stage=self.stage, failure=self.failure)
        (self.root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (self.root / "selections.json").write_text(json.dumps(self.selections, indent=2) + "\n")
        if self.args.sweep_grid == "asymmetric":
            (self.root / "grid.json").write_text(json.dumps(
                [row for case in self.cases for row in case.grid_rows], indent=2) + "\n")

    def screen(self, method="screen", stage="screening"):
        self.stage = stage
        self.checkpoint()
        print(f'SCREENING ({stage}): {min(self.args.workers, len(self.cases))} case workers; '
              'one solver thread each', flush=True)
        executor = ThreadPoolExecutor(max_workers=self.args.workers)
        futures = []
        try:
            futures = [executor.submit(getattr(case, method)) for case in self.cases]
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
        print(f'SCREENING COMPLETE ({stage}): all workers idle; subsequent full solves are serial', flush=True)

    def run(self):
        try:
            self.checkpoint()
            for voxels in self.args.cases:
                case = Case(self, voxels)
                self.cases.append(case)
                case.start()
                case.baselines()
            if self.args.sweep_grid == "asymmetric":
                self.screen("screen_grid", "unit_weight_grid")
                self.stage = "serial_unit_weight_grid"
                self.checkpoint()
                print("UNIT-WEIGHT GRID: full solves and grid repeats are serial", flush=True)
                for case in self.cases:
                    case.measure_grid()
                    self.checkpoint()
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
        self.grid_rows = []
        self.failed_grid = set()
        self.tuning_families = list(study.families)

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
        if self.ready.get("batch_protocol") != 2:
            raise RuntimeError("rebuild batch_error_scan: separate pre/post sweeps require batch protocol 2")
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

    def call(self, pre, post, cy, weight, limit, phase, repeat=0):
        if self.study.cancelled.is_set():
            raise RuntimeError("scan cancelled")
        self.serial += 1
        ident = (f'{"error_" if phase == "probe" else ""}v{self.voxels}_pre{pre}_post{post}_'
                 f'{"VW"[cy - 1]}_w{weight:03d}_{phase}_{repeat}_{self.serial}')
        timeout = 300 if self.voxels == 16 else 180 if self.voxels == 32 else 90
        started = time.monotonic() - self.study.begin
        proc = self.proc
        proc.stdin.write(f"{ident} {pre} {post} {cy} {weight} {limit} {timeout}\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"batch solver stopped: {self.folder / 'server.log'}")
        row = json.loads(line)
        if row.get("id") != ident:
            raise RuntimeError(f"unexpected response ID: {row.get('id')} != {ident}")
        if (row.get("pre_sweeps"), row.get("post_sweeps")) != (pre, post):
            raise RuntimeError("batch solver returned the wrong sweep counts")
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
                self.unit_cost[pre, post, cy] / -math.log(factor)
                if usable and (pre, post, cy) in self.unit_cost else None)
        self.study.emit(row, self.folder)
        return row

    def exact(self, pre, post, cy, weight, phase="verify"):
        key = pre, post, cy, weight
        if key not in self.full:
            self.full[key] = self.call(pre, post, cy, weight, 500, phase)
        return self.full[key]

    def baselines(self):
        # The first W solve stores the C++ reference vector for this case.
        reference = self.exact(1, 1, 2, 100, "baseline")
        if not reference["converged"]:
            raise RuntimeError(f"reference W(1,1) solve did not converge: {reference['id']}")
        if self.study.args.sweep_grid == "asymmetric":
            return
        for pre, post, cy in self.study.families:
            row = self.exact(pre, post, cy, 100, "baseline")
            if not row["converged"]:
                raise RuntimeError(f"unit-weight baseline did not converge: {row['id']}")
            self.unit_cost[pre, post, cy] = row["solve_s"] / max(1, row["iterations"])

    def screen_grid(self):
        for pre, post, cy in self.study.families:
            self.probe(pre, post, cy, 100)
        self.save_probes()

    def measure_grid(self):
        for pre, post, cy in self.study.families:
            first = self.exact(pre, post, cy, 100, "unit_grid")
            runs = [first]
            if first["converged"]:
                for repeat in range(1, self.study.args.grid_repeats):
                    runs.append(self.call(pre, post, cy, 100, 500, "grid_timing", repeat))
            converged = all(x["converged"] for x in runs)
            if not converged:
                self.failed_grid.add((pre, post, cy, 100))
            self.grid_rows.append(dict(
                voxels=self.voxels, cap=self.cap, states=self.ready["states"],
                pre_sweeps=pre, post_sweeps=post, cycle="VW"[cy-1], weight=1.,
                converged=converged, repeats=len(runs),
                requested_repeats=self.study.args.grid_repeats,
                median_solve_s=statistics.median(x["solve_s"] for x in runs) if converged else None,
                min_solve_s=min(x["solve_s"] for x in runs) if converged else None,
                max_solve_s=max(x["solve_s"] for x in runs) if converged else None,
                iterations=statistics.median(x["iterations"] for x in runs) if converged else None,
                status="converged" if converged else "timeout" if any(x["timedout"] for x in runs) else "failed",
                timing_ids=[x["id"] for x in runs]))
            if converged:
                self.unit_cost[pre, post, cy] = statistics.median(
                    x["solve_s"] / max(1, x["iterations"]) for x in runs)
        # Tune only the fastest measured pairs in each cycle family.
        self.tuning_families = []
        for cy in (1, 2):
            points = sorted([x for x in self.grid_rows if x["cycle"] == "VW"[cy-1] and x["converged"]],
                            key=lambda x: (x["median_solve_s"], x["pre_sweeps"], x["post_sweeps"]))
            for row in points[:self.study.args.tune_pairs]:
                self.tuning_families.append((row["pre_sweeps"], row["post_sweeps"], cy))
        (self.folder / "tuning_families.json").write_text(json.dumps(self.tuning_families, indent=2) + "\n")

    def probe(self, pre, post, cy, weight):
        key = pre, post, cy, weight
        if key not in self.probes:
            self.probes[key] = self.call(pre, post, cy, weight, self.study.args.probe_cycles, "probe")
        return self.probes[key]

    def ranked(self, pre, post, cy, lo=50, hi=199):
        rows = [x for (a, b, c, w), x in self.probes.items()
                if (a, b, c) == (pre, post, cy) and lo <= w <= hi and x["screening_usable"]]
        # Compare factors only within a fixed family. Its serial baseline cost is
        # constant, so this also minimizes the calibrated cost per log reduction.
        return sorted(rows, key=lambda x: (x["probe_residual_factor"], x["omega"]))

    def screen(self):
        for weight in list(range(50, 200, 10)) + [199]:
            for pre, post, cy in self.tuning_families:
                self.probe(pre, post, cy, weight)
        for pre, post, cy in self.tuning_families:
            ranked = self.ranked(pre, post, cy)
            best = ranked[0] if ranked else self.probes[pre, post, cy, 100]
            center = round(best["omega"] * 100)
            lo, hi = max(50, center - 5), min(199, center + 5)
            for weight in range(lo, hi + 1):
                self.probe(pre, post, cy, weight)
            for _ in range(2):
                ranked = self.ranked(pre, post, cy, lo, hi)
                if not ranked:
                    break
                weight = round(ranked[0]["omega"] * 100)
                if weight == lo and lo > 50:
                    newlo = max(50, lo - 5)
                    for value in range(newlo, lo):
                        self.probe(pre, post, cy, value)
                    lo = newlo
                elif weight == hi and hi < 199:
                    newhi = min(199, hi + 5)
                    for value in range(hi + 1, newhi + 1):
                        self.probe(pre, post, cy, value)
                    hi = newhi
                else:
                    break
        self.save_probes()
        print(f"SCREENED {self.voxels}: {len(self.probes)} probes", flush=True)

    def save_probes(self):
        (self.folder / "probe_estimates.json").write_text(
            json.dumps(list(self.probes.values()), indent=2, allow_nan=False) + "\n")

    def best_full(self, cy):
        candidates = [x for (pre, post, c, weight), x in self.full.items()
                      if c == cy and x["converged"] and (pre, post, c, weight) not in self.failed_grid]
        if not candidates:
            raise RuntimeError(f"no converged {'VW'[cy - 1]} setting for {self.voxels} voxels")
        return min(candidates, key=lambda x: (x["solve_s"], x["pre_sweeps"], x["post_sweeps"], x["omega"]))

    def verify_and_time(self):
        if self.study.args.protocol == "full":
            for weight in range(50, 200):
                for pre, post, cy in self.tuning_families:
                    self.exact(pre, post, cy, weight, "full_scan")
            (self.folder / "probe_estimates.json").write_text("[]\n")
        else:
            for pre, post, cy in self.tuning_families:
                for row in self.ranked(pre, post, cy)[:2]:
                    self.exact(pre, post, cy, round(row["omega"] * 100))
            for cy in (1, 2):
                best = self.best_full(cy)
                weight = round(best["omega"] * 100)
                for neighbor in (weight - 1, weight + 1):
                    if 50 <= neighbor <= 199:
                        self.exact(best["pre_sweeps"], best["post_sweeps"], cy, neighbor, "neighbor_verify")
        for cy in (1, 2):
            best = self.best_full(cy)
            key = best["pre_sweeps"], best["post_sweeps"], cy, round(best["omega"] * 100)
            timings = [best] + [self.call(*key, 500, "timing", repeat) for repeat in (1, 2)]
            if not all(row["converged"] for row in timings):
                raise RuntimeError(f"timing repeat failed: {key}, {self.voxels} voxels")
            self.study.selections.append(dict(
                voxels=self.voxels, cap=self.cap, cycle="VW"[cy - 1],
                sweeps=key[0] if key[0] == key[1] else None,
                pre_sweeps=key[0], post_sweeps=key[1], weight=key[3] / 100,
                iterations=[x["iterations"] for x in timings],
                median_solve_s=statistics.median(x["solve_s"] for x in timings),
                min_solve_s=min(x["solve_s"] for x in timings),
                max_solve_s=max(x["solve_s"] for x in timings),
                timing_ids=[x["id"] for x in timings]))
        tuned = next(x for x in self.study.selections
                     if x["voxels"] == self.voxels and x["cycle"] == "W")
        if (tuned["pre_sweeps"], tuned["post_sweeps"], round(tuned["weight"] * 100)) != (1, 1, 100):
            for repeat in (1, 2):
                self.call(1, 1, 2, 100, 500, "baseline_timing", repeat)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=int, choices=sorted(CASE_DATA), default=[64, 32, 16])
    parser.add_argument("--protocol", choices=["focused", "full"], default="focused")
    parser.add_argument("--probe-cycles", type=int, default=12)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=1,
                        help="concurrent case-screening workers; all full solves remain serial")
    parser.add_argument("--sweep-grid", choices=["symmetric", "asymmetric"], default="symmetric",
                        help="asymmetric tests all pre/post pairs 0..3 except (0,0) at weight one")
    parser.add_argument("--tune-pairs", type=int, default=3,
                        help="fastest unit-weight pairs per cycle to tune in asymmetric mode")
    parser.add_argument("--grid-repeats", type=int, default=1,
                        help="isolated timing runs per unit-weight grid cell; winners still get three")
    args = parser.parse_args(argv)
    args.executable = args.executable.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.executable.is_file() or not os.access(args.executable, os.X_OK):
        parser.error("--executable must name an executable batch solver")
    if args.tune_pairs < 1 or args.grid_repeats < 1:
        parser.error("--tune-pairs and --grid-repeats must be positive")
    if args.sweep_grid == "asymmetric" and args.protocol != "focused":
        parser.error("asymmetric mode uses --protocol focused; exhaustive damping for all pairs is not supported")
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
