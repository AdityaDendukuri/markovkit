#!/usr/bin/env python3
"""Large panels of V/W convergence curves, one panel per pre/post setting."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess


def sweep_pair(row):
    return (row.get("pre_sweeps", row.get("sweeps")),
            row.get("post_sweeps", row.get("sweeps")))


def load_curves(results):
    records = [json.loads(line) for line in (results / "records.jsonl").read_text().splitlines()]
    physical = {x["id"]: x for x in records if x.get("phase") != "probe"
                and x.get("metric_kind") == "l1_residual_bound" and x.get("omega") == 1}
    points = json.loads((results / "grid.json").read_text()) if (results / "grid.json").exists() else None
    groups = {}
    if points:
        for point in points:
            key = point["voxels"], point["cap"], point["pre_sweeps"], point["post_sweeps"], point["cycle"]
            if key in groups:
                raise ValueError("duplicate grid configuration")
            if any(i not in physical for i in point["timing_ids"]):
                raise ValueError("grid curve must refer to unit-weight physical solves, not screening or tuned weights")
            runs = [physical[i] for i in point["timing_ids"]]
            if any((x["voxels"], x["cap"], *sweep_pair(x), "VW"[x["cycles"]-1]) != key for x in runs):
                raise ValueError("grid cell refers to a different configuration")
            if point["converged"] != all(x["converged"] for x in runs):
                raise ValueError("grid convergence status disagrees with saved runs")
            groups[key] = runs
    else:
        for x in physical.values():
            key = x["voxels"], x["cap"], *sweep_pair(x), "VW"[x["cycles"]-1]
            groups.setdefault(key, []).append(x)
    curves = []
    for key, runs in sorted(groups.items()):
        if not runs:
            continue
        if any(not x.get("timing_isolated", True) for x in runs):
            raise ValueError("physical curve includes a contended solve")
        failed = [x for x in runs if not x["converged"]]
        representative = (max(failed, key=lambda x:x["solve_s"]) if failed else
                          sorted(runs, key=lambda x:(x["solve_s"],x["id"]))[len(runs)//2])
        for x in runs:
            if x["converged"] and not (x["error_bound"] < 1e-9 and x["l1_difference"] <= x["agreement_bound"]+1e-12):
                raise ValueError("curve solution failed its saved accuracy check")
        if any(len(h)!=3 or h[0]<0 or h[2]<0 for h in representative["history"]):
            raise ValueError("invalid convergence history")
        curves.append(dict(voxels=key[0],cap=key[1],pre=key[2],post=key[3],cycle=key[4],
                           representative=representative, converged=not failed,
                           repeats=len(runs), median_solve_s=statistics.median(x["solve_s"] for x in runs),
                           selection="slowest failed repeat" if failed else "middle repeat ordered by solve time"))
    if not curves:
        raise ValueError("no saved unit-weight physical solve histories")
    return curves, points is not None


def plot_curves(results, output):
    curves, grid = load_curves(results)
    output.mkdir(parents=True,exist_ok=True)
    fig=output/"figures";fig.mkdir(exist_ok=True)
    manifest=[];summaries=[]
    cases=sorted({(x["voxels"],x["cap"]) for x in curves})
    for voxels,cap in cases:
        group=[x for x in curves if (x["voxels"],x["cap"])==(voxels,cap)]
        lookup={(x["pre"],x["post"],x["cycle"]):x for x in group}
        if grid:
            panels=[(pre,post) for pre in range(4) for post in range(4)]
            nrows=ncols=4
        else:
            panels=sorted({(x["pre"],x["post"]) for x in group})
            ncols=min(4,len(panels));nrows=math.ceil(len(panels)/ncols)
        histories=[h for x in group for h in x["representative"]["history"]]
        bounds=[h[1] for h in histories if h[1] is not None and math.isfinite(h[1]) and h[1]>0]
        ymax=max(1.,10**math.ceil(math.log10(max(bounds)))) if bounds else 1.
        states=group[0]["representative"]["states"]
        for mode,coordinate in [("cycles",0),("time",2)]:
            xmax=max((h[coordinate] for h in histories),default=1.) or 1.
            name=f'curves_v{voxels}_cap{cap}_{mode}'
            caption=(f'{voxels} voxels, cap {cap}, {states:,} states; weight 1; panels = (pre,post); '
                     'V solid / W dashed; shared axes; dotted line = 1e-9')
            for extension in ("png","svg"):
                size=f'{max(1000,600*ncols)},{max(500,450*nrows)}'
                terminal=("pngcairo" if extension=="png" else "svg")
                commands=[f"set terminal {terminal} size {size} enhanced font 'Arial,16'",
                          f'set output {json.dumps(str(fig/(name+"."+extension)))}',
                          f'set multiplot layout {nrows},{ncols} rowsfirst title {json.dumps(caption)} font "Arial,19"',
                          'set lmargin 9','set rmargin 2','set bmargin 4','set tmargin 4']
                first=True
                for index,(pre,post) in enumerate(panels):
                    commands+=['unset label','unset arrow','unset key','set border 3','set tics nomirror',
                               'set xtics autofreq','set ytics autofreq','set logscale y','set format y "10^{%L}"',
                               'set format x "%g"',f'set xrange [0:{xmax*1.03}]',f'set yrange [1e-10:{ymax}]',
                               'set grid ytics lc rgb "#eeeeee"',f'set title "({pre},{post})"',
                               'set xlabel "multigrid cycles"' if mode=="cycles" else 'set xlabel "elapsed solve time (s)"',
                               'set ylabel "checked L1 error bound"' if index%ncols==0 else 'unset ylabel']
                    if (pre,post)==(0,0) and grid:
                        commands+=['unset logscale y','unset grid','unset border','unset xtics','unset ytics',
                                   'unset xlabel','unset ylabel','set label 1 "(0,0) excluded" at graph .5,.5 center tc rgb "#777777"',
                                   'plot NaN notitle']
                        continue
                    commands+=['set arrow 1 from graph 0,first 1e-9 to graph 1,first 1e-9 nohead dt 3 lc rgb "#aaaaaa"']
                    available=[lookup.get((pre,post,cycle)) for cycle in "VW"]
                    if not any(available):
                        commands+=['set label 1 "not measured" at graph .5,.5 center','plot NaN notitle']
                        continue
                    if first:
                        commands+=['set key bottom left font "Arial,13"'];first=False
                    plots=[];notes=[]
                    for cycle,color,dt,pt in [('V','#000000',1,7),('W','#777777',2,5)]:
                        item=lookup.get((pre,post,cycle))
                        if item is None:
                            notes.append(f'{cycle}: not measured');continue
                        x=item['representative'];data=[]
                        for h in x['history']:
                            if h[1] is not None and math.isfinite(h[1]) and h[1]>=0:
                                data.append((h[coordinate],max(h[1],1e-10)))
                        commands+=[f'${cycle} << EOD']+[f'{a} {b}' for a,b in data]+['EOD']
                        if data:
                            commands+=[f'${cycle}last << EOD',f'{data[-1][0]} {data[-1][1]}','EOD']
                            plots.append(f'${cycle} using 1:2 with lines lw 2.2 dt {dt} lc rgb "{color}" title "{cycle}-cycle"')
                            plots.append(f'${cycle}last using 1:2 with points pt {pt if item["converged"] else 2} ps .7 lc rgb "{color}" notitle')
                        status='' if item['converged'] else ' FAIL'
                        notes.append(f'{cycle}: {x["iterations"]} cycles, {x["solve_s"]:.3g} s{status}')
                    commands.append(f'set title "({pre},{post})\\n'+ ' | '.join(notes)+'" font "Arial,14"')
                    commands.append('plot '+', '.join(plots) if plots else 'plot NaN notitle')
                commands+=['unset multiplot']
                script='\n'.join(commands)+'\n'
                (fig/(name+'_'+extension+'.gp')).write_text(script)
                subprocess.run(['gnuplot'],input=script,text=True,check=True)
            manifest.append(dict(voxels=voxels,cap=cap,mode=mode,png=f'figures/{name}.png',svg=f'figures/{name}.svg',
                                 shared_xmax=xmax*1.03,shared_yrange=[1e-10,ymax],panels=panels))
        for item in group:
            x=item['representative']
            summaries.append(dict(voxels=voxels,cap=cap,pre_sweeps=item['pre'],post_sweeps=item['post'],
                                  cycle=item['cycle'],weight=1,representative_id=x['id'],converged=item['converged'],
                                  repeats=item['repeats'],iterations=x['iterations'],representative_solve_s=x['solve_s'],
                                  median_solve_s=item['median_solve_s'],selection=item['selection']))
    with (output/'curve_grid_summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (output/'curve_grid_metadata.json').write_text(json.dumps(dict(figures=manifest,representatives=summaries,
        quantity='recomputed L1 residual / sigma, physical full solves only; not screening norms',
        selection='middle repeat by solve time; any failed configuration shows its slowest failed repeat',
        clipped_below=1e-10,clip_note='bounds below the common axis floor, including zero, are displayed at the floor; raw values retained',
        timing='saved isolated full-solve histories; no new solver runs'),indent=2)+'\n')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    manifest=plot_curves(args.results,args.output_dir)
    print(f'Generated {len(manifest)} multi-panel curve figures from saved full-solve histories')


if __name__=='__main__':
    main()
