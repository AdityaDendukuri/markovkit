#!/usr/bin/env python3
"""Plot measured unit-weight pre/post grids; failed cells are never timed successes."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess

PAIRS = {(pre, post) for pre in range(4) for post in range(4) if pre + post}


def plot_grid(results, output):
    points = json.loads((results / "grid.json").read_text())
    raw = {x["id"]: x for x in map(json.loads, (results / "records.jsonl").read_text().splitlines())}
    cases = sorted({x["voxels"] for x in points})
    if not cases:
        raise ValueError("no completed unit-weight grid cells")
    rows, references = [], {}
    for voxels in cases:
        group = [x for x in points if x["voxels"] == voxels]
        for cycle in "VW":
            cells = [x for x in group if x["cycle"] == cycle]
            keys = [(x["pre_sweeps"], x["post_sweeps"]) for x in cells]
            if len(keys) != 15 or set(keys) != PAIRS:
                raise ValueError(f"incomplete/duplicate grid for {voxels} voxels, {cycle}")
        reference = next(x for x in group if (x["cycle"], x["pre_sweeps"], x["post_sweeps"]) == ("W", 1, 1))
        if not reference["converged"]:
            raise ValueError("unit-weight W(1,1) reference did not converge")
        references[voxels] = reference["median_solve_s"]
        for point in group:
            runs = [raw[i] for i in point["timing_ids"]]
            if not all(x["timing_isolated"] and x["phase"] != "probe" for x in runs):
                raise ValueError("grid cell contains nonisolated or screening timings")
            for run in runs:
                if (run["pre_sweeps"], run["post_sweeps"], "VW"[run["cycles"]-1], run["omega"]) != (point["pre_sweeps"], point["post_sweeps"], point["cycle"], 1):
                    raise ValueError("grid cell refers to the wrong physical solve")
                if run["converged"] and not (run["error_bound"] < 1e-9 and run["l1_difference"] <= run["agreement_bound"] + 1e-12):
                    raise ValueError("grid solution failed accuracy/agreement check")
            if point["converged"]:
                if not all(x["converged"] for x in runs):
                    raise ValueError("failed repeat labeled converged")
                if not math.isclose(point["median_solve_s"], statistics.median(x["solve_s"] for x in runs), rel_tol=1e-12):
                    raise ValueError("grid median does not match its saved runs")
            row = {key: value for key, value in point.items() if key != "timing_ids"}
            row["relative_solve_time"] = (point["median_solve_s"] / references[voxels] if point["converged"] else None)
            rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    fig = output / "figures"
    fig.mkdir(exist_ok=True)
    with (output / "grid_summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    winners = []
    for mode in ("runtime", "cycles"):
        valid = [x for x in rows if x["converged"]]
        value = lambda x: math.log2(x["relative_solve_time"] if mode == "runtime" else x["iterations"])
        cmin = math.floor(min(value(x) for x in valid))
        cmax = max(cmin + 1, math.ceil(max(value(x) for x in valid)))
        name = "sweep_grid" if mode == "runtime" else "sweep_grid_cycles"
        caption = ("Weight 1; color = time / unit-weight W(1,1) grid time" if mode == "runtime" else "Weight 1; color = multigrid cycle count")
        repeat_counts = sorted({x["requested_repeats"] for x in rows})
        caption += f"; {','.join(map(str,repeat_counts))} run(s) per cell; labels = seconds / cycles; * fastest pair in panel"
        for extension in ("png", "svg"):
            terminal = (f"pngcairo size 2200,{max(650, len(cases)*550)}" if extension == "png" else f"svg size 2200,{max(650, len(cases)*550)}")
            commands = [f"set terminal {terminal} enhanced font 'Arial,19'", f"set output {json.dumps(str(fig/(name+'.'+extension)))}",
                        f"set multiplot layout {len(cases)},2 rowsfirst title {json.dumps(caption)} font 'Arial,17'",
                        "set border 3", "set tics nomirror", "set xrange [-0.5:3.5]", "set yrange [-0.5:3.5]",
                        "set xtics 0,1,3", "set ytics 0,1,3", 'set xlabel "post-smoothing sweeps"', 'set ylabel "pre-smoothing sweeps"',
                        f"set cbrange [{cmin}:{cmax}]", f'set palette defined ({cmin} "#404040", {cmax} "#f2f2f2")',
                        "set lmargin 9", "set bmargin 4", "set size ratio 0.8", "unset key"]
            ticks = [(2**x, x) for x in range(cmin, cmax+1)]
            commands += ['set cbtics (' + ', '.join(f'"{n:g}{"x" if mode=="runtime" else ""}" {v}' for n,v in ticks) + ')',
                         'set cblabel "relative solve time"' if mode == "runtime" else 'set cblabel "cycles"']
            for voxels in cases:
                for cycle in "VW":
                    group = [x for x in rows if x["voxels"] == voxels and x["cycle"] == cycle]
                    lookup = {(x["pre_sweeps"], x["post_sweeps"]): x for x in group}
                    good = [x for x in group if x["converged"]]
                    best = min(good, key=lambda x:(x["median_solve_s"],x["pre_sweeps"],x["post_sweeps"])) if good else None
                    if mode == "runtime" and extension == "png" and best:
                        winners.append({key:best[key] for key in ["voxels","cycle","pre_sweeps","post_sweeps","median_solve_s"]})
                    commands += ['unset label', 'unset object', f'set title "{voxels} voxels, cap {group[0]["cap"]}: {cycle}-cycle ({group[0]["states"]:,} states)"', '$grid << EOD']
                    for pre in range(4):
                        for post in range(4):
                            point = lookup.get((pre,post))
                            commands.append(f'{post} {pre} {value(point) if point and point["converged"] else "NaN"}')
                        commands.append('')
                    commands += ['EOD']
                    index = 1
                    for pre in range(4):
                        for post in range(4):
                            point = lookup.get((pre,post))
                            if point is None:
                                text, color = 'excluded', '#777777'
                            elif not point["converged"]:
                                text, color = ('TIMEOUT' if point["status"] == "timeout" else 'FAILED'), '#000000'
                                commands.append(f'set object {index} rect from {post-.5},{pre-.5} to {post+.5},{pre+.5} front fillstyle pattern 4 border lc rgb "#bbbbbb"')
                            else:
                                star = '*' if point is best else ''
                                seconds = (f'{point["median_solve_s"]:.2f}' if point["median_solve_s"] >= .01 else f'{point["median_solve_s"]:.2g}')
                                text = f'{seconds} s{star}\\n{point["iterations"]:g} cycles'
                                color = '#ffffff' if (value(point)-cmin)/(cmax-cmin)<.43 else '#000000'
                            commands.append(f'set label {index} "{text}" at {post},{pre} center front tc rgb "{color}" font "Arial,16"')
                            index += 1
                    commands.append('plot $grid using 1:2:3 with image notitle')
            commands.append('unset multiplot')
            script = '\n'.join(commands)+'\n'
            (fig/(name+'_'+extension+'.gp')).write_text(script)
            subprocess.run(['gnuplot'], input=script, text=True, check=True)
    (output/'grid_figure_metadata.json').write_text(json.dumps(dict(
        weight=1, expected_pairs=sorted(PAIRS), runtime_reference='unit-weight W(1,1) grid measurement for each case',
        grid_runs_per_cell=sorted({x['requested_repeats'] for x in rows}),
        failed_cells=[dict(voxels=x['voxels'],cycle=x['cycle'],pre=x['pre_sweeps'],post=x['post_sweeps'],status=x['status']) for x in rows if not x['converged']],
        fastest_unit_weight_pairs=winners, measurements='isolated physical solves only; screening times excluded'),indent=2)+'\n')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    rows=plot_grid(args.results,args.output_dir)
    print(f'Generated runtime/cycle heat maps for {len(rows)} measured grid cells')


if __name__=='__main__':
    main()
