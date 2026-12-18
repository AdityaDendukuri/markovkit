#!/usr/bin/env python3
"""Summarize completed cases; no plotting dependencies except gnuplot."""
import argparse,csv,json,math,statistics,subprocess,sys
from pathlib import Path
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=base/'results');p.add_argument('--output-dir',type=Path,default=base);a=p.parse_args();r=a.output_dir;r.mkdir(parents=True,exist_ok=True);results=a.results
raw=[json.loads(z) for z in (results/'records.jsonl').read_text().splitlines()]
selected=json.loads((results/'selections.json').read_text())
metadata=json.loads((results/'metadata.json').read_text()) if (results/'metadata.json').exists() else {}
workers=metadata.get('screening_workers',1)
probe_cycles=metadata.get('probe_cycles',12)
parallel_ranking=metadata.get('screening_ranking')=='fitted_error_factor'
asymmetric=metadata.get('sweep_grid')=='asymmetric'
def pair(x):return (x.get('pre_sweeps',x.get('sweeps')),x.get('post_sweeps',x.get('sweeps')))
byid={x['id']:x for x in raw};cases=sorted({x['voxels'] for x in selected})
fig=r/'figures';fig.mkdir(exist_ok=True)
summary=[];checks=[];representatives=[]
for v in cases:
 for tag in ['original W','tuned V','tuned W']:
  if tag=='original W':
   runs=[x for x in raw if x['voxels']==v and x['cycles']==2 and pair(x)==(1,1) and x['omega']==1 and x['phase'] in ['baseline','baseline_timing','timing']]
  else:
   s=next(x for x in selected if x['voxels']==v and x['cycle']==tag[-1]);runs=[byid[i] for i in s['timing_ids']]
  assert len(runs)==3,(v,tag,len(runs))
  assert all(x['converged'] and x['error_bound']<1e-9 for x in runs)
  assert len({(x['fingerprint'],x['iterations']) for x in runs})==1
  assert all(x['l1_difference']<=x['agreement_bound']+1e-12 for x in runs)
  representative=sorted(runs,key=lambda x:x['solve_s'])[1];representatives.append(dict(voxels=v,label=tag,id=representative['id']))
  x=runs[0];summary.append(dict(voxels=v,cap=x['cap'],states=x['states'],label=tag,sweeps=x.get('sweeps'),pre_sweeps=pair(x)[0],post_sweeps=pair(x)[1],weight=x['omega'],cycles=x['iterations'],median_s=statistics.median(x['solve_s'] for x in runs),min_s=min(x['solve_s'] for x in runs),max_s=max(x['solve_s'] for x in runs),max_error_bound=max(x['error_bound'] for x in runs),max_l1_difference=max(x['l1_difference'] for x in runs),setup_s=x['setup_s'],representative_id=representative['id']))
  checks.append(dict(voxels=v,label=tag,repeats=3,identical_solution_fingerprints=True,identical_iteration_counts=True,all_converged=True,reference_agreement=True))
(r/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (r/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
full=[x for x in raw if x['phase']!='probe'];probes=[x for x in raw if x['phase']=='probe']
keys=['id','voxels','cap','states','phase','sweeps','pre_sweeps','post_sweeps','cycles','omega','iterations','error_bound','converged','timedout','solve_s','l1_difference','agreement_bound','fingerprint']
with (r/'completed_full_solves.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(full)
# Iteration counts may differ slightly across architectures. Validate actual
# convergence and solution agreement rather than hard-coded local cycle counts.
if metadata.get('timing_order'):
 for x in full:
  assert x.get('timing_isolated'),x['id']
  assert not any(y['id']!=x['id'] and max(x['request_start_s'],y['request_start_s'])<min(x['request_end_s'],y['request_end_s']) for y in raw),x['id']
(r/'validation.json').write_text(json.dumps(dict(checks=checks,screening_workers=workers,all_full_timings_serial=bool(metadata.get('timing_order')),full_solves=len(full),failed_full_solves=sum(not x['converged'] for x in full),probes=len(probes),all_converged_full_solves_agree=all(x['l1_difference']<=x['agreement_bound']+1e-12 for x in full if x['converged']),max_converged_solution_difference=max(x['l1_difference'] for x in full if x['converged'])),indent=2)+'\n')
(r/'figure_metadata.json').write_text(json.dumps(dict(representatives=representatives,screen=f'{probe_cycles}-cycle weighted random-error norm, log-linear fit over last 8 positive samples; not a spectral-radius estimate or full physical solve',accuracy='recomputed L1 residual divided by sigma; algebraic error only',timing='median and min/max of three full solves; hierarchy setup excluded'),indent=2)+'\n')
styles=[('original W','#888888',2,5),('tuned V','#000000',1,7),('tuned W','#555555',3,9)]
for mode in (['comparison'] if asymmetric else ['comparison','screen']):
 for ext,term in [('png',"pngcairo size 2250,1450 enhanced font 'Arial,20'"),('svg',"svg size 2250,1450 enhanced font 'Arial,20'")]:
  commands=[f'set terminal {term}',f"set output '{fig/(mode+'.'+ext)}'",f'set multiplot layout {2 if mode=="comparison" else len(cases)},3 rowsfirst', 'set border 3','set tics nomirror','set grid ytics lc rgb "#e5e5e5"','set lmargin 11','set bmargin 4']
  if mode=='comparison':
   for row in [0,1]:
    for v in cases:
     group=[x for x in summary if x['voxels']==v];plots=[]
     commands+=['unset arrow','unset label','unset logscale','set format y "%g"','set xtics autofreq',f'set title "{v} voxels, cap {group[0]["cap"]}: {group[0]["states"]:,} states"']
     if row==0:
      commands+=['unset key','set yrange [0:*]','set xrange [0.5:3.5]','set ylabel "solve time (s), median and range"','unset xlabel','set xtics ("original W" 1,"tuned V" 2,"tuned W" 3)']
      for i,(tag,color,dt,pt) in enumerate(styles,1):
       x=next(z for z in group if z['label']==tag);commands +=[f'$d{i} << EOD',f'{i} {x["median_s"]} {x["min_s"]} {x["max_s"]}','EOD',f'set label {i} "({x["pre_sweeps"]},{x["post_sweeps"]}), w={x["weight"]:.2f}\\n{x["cycles"]} cycles" at {i},{x["max_s"]} offset 0,2 center font "Arial,15"'];plots.append(f'$d{i} using 1:2:3:4 with yerrorbars pt {pt} ps 1.6 lw 2.5 lc rgb "{color}" notitle')
      top=max(x['max_s'] for x in group);commands +=[f'set yrange [0:{top*1.30}]']
     else:
      commands+=['set key top right font "Arial,16"','set logscale y','set format y "10^{%L}"','set xrange [0:*]','set yrange [1e-10:1e7]','set xlabel "elapsed solve time (s)"','set ylabel "checked L1 algebraic error bound"','set arrow 1 from graph 0,first 1e-9 to graph 1,first 1e-9 nohead dt 2 lc rgb "#aaaaaa"']
      for i,(tag,color,dt,pt) in enumerate(styles,1):
       x=next(z for z in group if z['label']==tag);h=byid[x['representative_id']]['history'];commands +=[f'$d{i} << EOD']+[f'{z[2]} {z[1]}' for z in h if z[1] is not None and z[1]>0]+['EOD'];plots.append(f'$d{i} using 1:2 with lines lw 2.5 dt {dt} lc rgb "{color}" title "{tag}"')
     commands +=['plot '+', '.join(plots)]
  else:
   for v in cases:
    estimates=json.loads((results/f'v{v}_cap{next(x["cap"] for x in summary if x["voxels"]==v)}/probe_estimates.json').read_text())
    for nu in [1,2,3]:
     commands +=['unset logscale','unset label','set format y "%g"','set xrange [0.45:2.02]','set yrange [0:1.25]','set xtics 0.25','set xlabel "relaxation weight"','set ylabel "fitted error reduction per cycle"',f'set title "{v} voxels, ({nu},{nu}) smoothing"','set key top left font "Arial,16"','set arrow 1 from graph 0,first 1 to graph 1,first 1 nohead dt 2 lc rgb "#aaaaaa"'];plots=[]
     for cy,color,dt,pt in [(1,'#000000',1,7),(2,'#777777',2,5)]:
      data=sorted([x for x in estimates if x['sweeps']==nu and x['cycles']==cy],key=lambda x:x['omega']);commands +=[f'$p{cy} << EOD']+[f'{x["omega"]} {x["probe_residual_factor"] if x["probe_residual_factor"] is not None else "NaN"}' for x in data]+['EOD'];plots.append(f'$p{cy} using 1:2 with linespoints pt {pt} ps 0.55 lw 2 dt {dt} lc rgb "{color}" title "{"VW"[cy-1]}-cycle"')
     commands+=['plot '+', '.join(plots)]
  commands+=['unset multiplot'];script='\n'.join(commands)+'\n';(fig/f'{mode}_{ext}.gp').write_text(script);subprocess.run(['gnuplot'],input=script,text=True,check=True)
subprocess.run([sys.executable,str(base/'plot_sweep_curves.py'),'--results',str(results),'--output-dir',str(r)],check=True)
screen_ranking=('fitted error reduction per cycle within each fixed cycle/sweep family' if parallel_ranking else 'seconds per logarithmic error reduction')
lines=['# Relaxation tuning on larger voxel systems','', 'This study compares the coupled paper solver with block ILU Gauss–Seidel smoothing. The hierarchy, transfer weights, coarse operators, bottom solve, right-hand side, and initial guess are unchanged across weights. The selected settings reach a recomputed L1 algebraic error bound below 1e-9; unsuccessful grid solves are shown explicitly.','', '## Fully verified comparisons','', '| Voxels | Cap | States | Method | Sweeps | Weight | Cycles | Median solve (s) | Range (s) |','|---:|---:|---:|:---|:---:|---:|---:|---:|:---|']
for x in summary:lines.append(f'| {x["voxels"]} | {x["cap"]} | {x["states"]:,} | {x["label"]} | ({x["pre_sweeps"]},{x["post_sweeps"]}) | {x["weight"]:.2f} | {x["cycles"]} | {x["median_s"]:.3f} | {x["min_s"]:.3f}–{x["max_s"]:.3f} |')
lines+=['','![Solve time and accuracy](figures/comparison.png)','','## What the comparison shows','']
for v in cases:
 g={x['label']:x for x in summary if x['voxels']==v};a,b,c=(g[k] for k in ['original W','tuned V','tuned W']);lines.append(f'- {v} voxels: the best verified V setting takes {b["median_s"]/c["median_s"]:.2f} times the tuned W time. Tuned W takes {c["median_s"]/a["median_s"]:.2f} times the original W(1,1), weight-one time.')
if asymmetric:
 lines+=['',f'The unit-weight grid tests all 15 pre/post pairs from 0 through 3 except (0,0), for both V and W. Each configuration requests {metadata.get("grid_repeats",1)} isolated timing run(s). Only the fastest {metadata.get("tune_pairs_per_cycle",3)} converged pairs per cycle receive damping refinement.']
lines+=['','The panel figures below compare V and W at weight one for each pre/post setting. Curves use saved full-solve histories, with shared axes within each case. A converged configuration shows the middle repeat ordered by solve time; any failed configuration shows its slowest failed repeat. The dotted line marks the 1e-9 algebraic error target. Screening norms and tuned-weight histories are excluded.']
for v in cases:
 cap=next(x['cap'] for x in summary if x['voxels']==v)
 lines+=['',f'![{v}-voxel convergence by cycle](figures/curves_v{v}_cap{cap}_cycles.png)','',f'![{v}-voxel convergence by time](figures/curves_v{v}_cap{cap}_time.png)']
lines+=['','These are best tested settings from a focused search, rather than guaranteed global optima. Selection uses a single full-solve timing per candidate followed by three timing runs for the selected V and W settings and the original W baseline. Differences comparable to the observed timing range should not be interpreted as reliable speedups.','','## Search and verification','',f'The broad damping screen uses weights 0.50 through 1.90 at spacing 0.10, plus 1.99, for both cycles. Promising windows are refined to 0.01. A {probe_cycles}-cycle deterministic weighted random-error test ranks candidates by {screen_ranking}; it is a screening diagnostic, not a physical solve or an asymptotic convergence factor. The two best screened weights in each family are checked with full solves, alongside every unit-weight baseline. Adjacent hundredths around the best measured V and W settings are then checked with full solves. The final settings and original W baseline receive three timing runs each.','',('' if asymmetric else '![Error-propagation screening](figures/screen.png)'),' ',f'Screening uses up to {workers} concurrent case workers, with one solver thread each. Every screening stage finishes before the next full-solve stage begins. Reference baselines, unit-weight grid measurements, full-solve verification, and final timing repeats are serial. Contended screening runtimes are not used to rank weights; the reported runtime comparisons use isolated full solves.' if parallel_ranking else 'Screening estimates are followed by full-tolerance verification to check for slower convergence later in the physical solve.','','The batch harness reuses a fixed hierarchy and factors across experiments, resetting all iterates and changing only the cycle type, sweep count, and relaxation weight. A small-case comparison verifies bitwise equality of full solution vectors and iteration counts with the standalone paper driver, including after interleaved parameter changes and a random-error probe. Full converged solutions on the large cases are checked against the original W solution using the sum of their algebraic error bounds. Timing excludes hierarchy construction and includes the per-cycle residual checks. Setup time is saved separately in summary.csv.','','## Scope','','These cases use fixed population caps and have substantial absorbing FSP loss. They test the linear solver on large spatial state spaces; they do not resolve the Schlögl bistable distribution. Each run solves one backward-Euler system with sigma=0.05, diffusivity=1 on a reflecting unit interval. Initial populations are 8 for 16 voxels and 4 for 32 and 64 voxels, at fixed physical positions. The caps differ between cases, so this is not a fixed-cap spatial scaling curve. The bound controls algebraic error in that linear system, not FSP truncation or time discretization error.','','Each solver uses one thread. Failed or limited solves are retained in records.jsonl. See validation.json and figure_metadata.json for verification and plot provenance.']
(r/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2));print('Figures, report, and validation written')
