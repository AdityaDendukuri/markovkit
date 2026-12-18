#!/usr/bin/env python3
"""Compare V, W, and accurate first-coarse correction with identical fine smoothing.

Build the first_coarse_comparison CMake target, then run, for example::

    python3 benchmark_first_coarse.py --executable ~/rdme-relax-build/first_coarse_comparison \
        --output-dir ~/rdme-relax-results/first-coarse --cases 64 32 16 --repeats 3

Only one solver runs at a time. A warmup W solve supplies the numerical reference;
subsequent V/W/accurate runs rotate order across repeats. The accurate variant
repeats the existing coarse W-cycle from zero until a true relative L1 residual
of 1e-8 is reached. All variants retain the same fine smoother and transfers.
Results, convergence curves, and the report are written outside the repository.
Use --plot-only with the output directory to regenerate figures without solving.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import statistics
import subprocess
import time
from types import SimpleNamespace

CASE_DATA={64:(4,4),32:(6,4),16:(10,8)}
MODES=('V','W','A')


def validate(row,rtol):
    if row['converged']:
        if not row['error_bound']<1e-9:raise RuntimeError('fine tolerance not met')
        if row['l1_difference'] is None or row['l1_difference']>row['agreement_bound']+1e-12:raise RuntimeError('fine solution disagrees with reference')
        if row['mode']=='A':
            if not row['coarse_targets_met'] or row['inner_failed']:raise RuntimeError('inaccurate inner solve labeled successful')
            if any(not c['target_met'] or c['residual_l1']>rtol*c['rhs_l1'] for c in row['coarse_history']):raise RuntimeError('true coarse residual target not met')


def summarize(args,rows):
    summary=[]
    for v in args.cases:
        for mode in MODES:
            group=[x for x in rows if x['voxels']==v and x['mode']==mode and x['phase']=='timing']
            if len(group)!=args.repeats:continue
            good=[x for x in group if x['converged']];complete=len(good)==len(group);x=group[0]
            if complete and len({(x['iterations'],x['fingerprint']) for x in group})!=1:raise RuntimeError('repeated identical solves changed their numerical result')
            selected=sorted(good,key=lambda x:x['solve_s'])[len(good)//2] if good else None
            summary.append(dict(voxels=v,cap=x['cap'],states=x['states'],first_coarse_states=x['first_coarse_states'],mode=mode,
                pre_sweeps=args.pre_sweeps,post_sweeps=args.post_sweeps,weight=args.omega,repeats=len(group),converged_repeats=len(good),all_converged=complete,
                outer_cycles=x['iterations'] if complete else None,
                median_solve_s=statistics.median(x['solve_s'] for x in group) if complete else None,
                min_solve_s=min(x['solve_s'] for x in group) if complete else None,max_solve_s=max(x['solve_s'] for x in group) if complete else None,
                setup_s=x['setup_s'],median_setup_plus_solve_s=statistics.median(x['setup_s']+x['solve_s'] for x in group) if complete else None,
                first_coarse_visits=x['first_coarse_visits'] if complete else None,
                median_coarse_solve_s=statistics.median(x['coarse_solve_s'] for x in group) if complete else None,
                median_coarse_checks_s=statistics.median(x['coarse_checks_s'] for x in group) if complete else None,
                max_coarse_relative_residual=max(x['coarse_max_relative_residual'] for x in good) if good else None,
                max_error_bound=max(x['error_bound'] for x in good) if good else None,
                max_l1_difference=max(x['l1_difference'] for x in good) if good else None,
                peak_rss_bytes=max(x['rss_bytes'] for x in group),representative_id=selected['id'] if selected else None,
                failures='; '.join(sorted({x['failure'] or ('timeout' if x['timedout'] else 'outer tolerance not reached') for x in group if not x['converged']}))))
    for x in summary:
        w=next((y for y in summary if y['voxels']==x['voxels'] and y['mode']=='W'),None)
        x['speedup_vs_W']=(w['median_solve_s']/x['median_solve_s'] if w and x['all_converged'] and w['all_converged'] else None)
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if summary:
        with (args.output_dir/'summary.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    return summary


def figures(args,rows,summary):
    if not shutil.which('gnuplot'):
        print('gnuplot unavailable; data saved. Install it and rerun with --plot-only.',flush=True);return
    folder=args.output_dir/'figures';folder.mkdir(exist_ok=True);byid={x['id']:x for x in rows}
    for extension in ('png','svg'):
        term='pngcairo' if extension=='png' else 'svg'
        commands=[f"set terminal {term} size {800*len(args.cases)},1800 enhanced font 'Arial,18'",
                  f'set output {json.dumps(str(folder/("first_coarse_comparison."+extension)))}',
                  f'set multiplot layout 3,{len(args.cases)} rowsfirst title "Identical fine smoothing; A solves the first coarse equation to relative L1 residual {args.inner_rtol:g}"',
                  'set border 3','set tics nomirror','set grid ytics lc rgb "#eeeeee"','set lmargin 11','set bmargin 4']
        for axis in ('cycles','time','coarse'):
            for v in args.cases:
                group=[x for x in summary if x['voxels']==v];commands+=['unset label','unset arrow','set key top right font "Arial,13"','set xtics autofreq',
                    f'set title "{v} voxels, cap {group[0]["cap"]}: {group[0]["states"]:,} states"',
                    'set xrange [0:*]','set logscale y','set format y "10^{%L}"']
                if axis=='coarse':
                    ymin=min(1e-12,args.inner_rtol*.01);commands +=[f'set yrange [{ymin}:*]','set xlabel "outer cycles"','set ylabel "relative first-coarse residual"',f'set arrow 1 from graph 0,first {args.inner_rtol} to graph 1,first {args.inner_rtol} nohead dt 3 lc rgb "#aaaaaa"']
                else:
                    commands +=['set yrange [1e-10:1e7]','set ylabel "checked L1 algebraic error bound"','set xlabel "outer cycles"' if axis=='cycles' else 'set xlabel "elapsed solve time (s)"','set arrow 1 from graph 0,first 1e-9 to graph 1,first 1e-9 nohead dt 3 lc rgb "#aaaaaa"']
                plots=[]
                for index,(mode,color,dt) in enumerate([('V','#000000',1),('W','#777777',2),('A','#000000',3)]):
                    s=next(x for x in group if x['mode']==mode)
                    if not s['all_converged']:
                        commands.append(f'set label {index+1} "{mode}: failed / incomplete" at graph .03,{.9-index*.08} front');continue
                    row=byid[s['representative_id']]
                    if axis=='coarse':data=[(c['outer'],max(c['relative'],ymin)) for c in row['coarse_history'] if c['relative'] is not None and math.isfinite(c['relative'])]
                    else:data=[(h[0 if axis=='cycles' else 2],max(h[1],1e-10)) for h in row['history'] if h[1] is not None and math.isfinite(h[1]) and h[1]>=0]
                    commands +=[f'$d{index} << EOD']+[f'{a} {b}' for a,b in data]+['EOD']
                    label='V (accurate first coarse)' if mode=='A' else mode+'-cycle'
                    plots.append(f'$d{index} using 1:2 with lines lw 2.2 dt {dt} lc rgb "{color}" title "{label}"')
                commands.append('plot '+', '.join(plots) if plots else 'plot NaN notitle')
        commands+=['unset multiplot'];script='\n'.join(commands)+'\n';(folder/f'first_coarse_{extension}.gp').write_text(script);subprocess.run(['gnuplot'],input=script,text=True,check=True)
    (args.output_dir/'figure_metadata.json').write_text(json.dumps(dict(representatives=[x['representative_id'] for x in summary if x['all_converged']],selection='middle successful repeat by final solve time; failed/incomplete groups annotated',fine_quantity='true L1 residual divided by sigma',coarse_quantity='true L1 first-coarse residual / L1 coarse RHS',plot_floor='fine bounds clipped below 1e-10; zero coarse ratios shown at lower axis floor; raw values retained'),indent=2)+'\n')


def report(args,summary):
    lines=['# Accurate first-coarse solve diagnostic','',f'All variants use ({args.pre_sweeps},{args.post_sweeps}) structured block-ILU smoothing, weight {args.omega:g}, one thread, and a fine algebraic error bound below 1e-9. A repeatedly applies the existing W-cycle to the first coarse equation until its recomputed L1 residual is at most {args.inner_rtol:g} times the coarse RHS norm. The hierarchy, rates, transfers, bottom solve, initial guess, and fine smoothing are unchanged.','',
           '| Voxels | Cap | Mode | Outer cycles | First-coarse visits | Median solve (s) | Range (s) |','|---:|---:|:---:|---:|---:|---:|:---|']
    for x in summary:
        if x['all_converged']:lines.append(f'| {x["voxels"]} | {x["cap"]} | {x["mode"]} | {x["outer_cycles"]} | {x["first_coarse_visits"]} | {x["median_solve_s"]:.3f} | {x["min_solve_s"]:.3f}–{x["max_solve_s"]:.3f} |')
        else:lines.append(f'| {x["voxels"]} | {x["cap"]} | {x["mode"]} | failed | — | — | {x["failures"]} |')
    lines+=['','![Convergence, runtime, and coarse residuals](figures/first_coarse_comparison.png)','',
        'V and W use their original recursive cycles, instrumented only to check the first-coarse residual before prolongation. Those diagnostic checks are included in all reported solve times, including A; their measured cost is saved separately. Setup is performed once per case and shared by all variants, with no new direct factorization for A. All timing runs are serial, with mode order rotated between repeats. Warmup W solves establish the reference solution and are excluded from timing summaries.','',
        'The inner stopping condition measures coarse-equation accuracy, not multigrid convergence. Tight coarse solves need not improve the outer iteration for this nonsymmetric system. Failed inner solves and outer iteration/time limits are retained explicitly, and no speedup is reported for incomplete groups.','',
        'The fixed population caps make these algebraic solver stress tests, not resolved Schlögl bistability simulations. Fine residual bounds do not control FSP truncation or time-discretization error. Different caps prevent interpreting these cases as a controlled voxel-scaling curve.']
    (args.output_dir/'REPORT.md').write_text('\n'.join(lines)+'\n')


class Server:
    def __init__(self,args,v):self.args=args;self.v=v;self.proc=None;self.stderr=None;self.folder=args.output_dir/f'v{v}'
    def read(self,timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout,selectors.EVENT_READ)
            if not selector.select(timeout):raise RuntimeError(f'no batch response before timeout: {self.folder}')
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError(f'diagnostic solver stopped: {self.folder/"server.log"}')
        return json.loads(line)
    def start(self):
        self.folder.mkdir(exist_ok=True);self.stderr=(self.folder/'server.log').open('w');cap,initial=CASE_DATA[self.v]
        args=self.args;env={**os.environ,**{k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']}}
        self.proc=subprocess.Popen([str(args.executable),str(self.v),str(cap),str(initial),'--pre-sweeps',str(args.pre_sweeps),'--post-sweeps',str(args.post_sweeps),'--omega',str(args.omega),'--inner-rtol',str(args.inner_rtol),'--inner-max-visits',str(args.inner_max_visits)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,env=env,bufsize=1)
        self.ready=self.read(600)
        if self.ready.get('coarse_comparison_protocol')!=1:raise RuntimeError('rebuild the first_coarse_comparison target')
        (self.folder/'setup.json').write_text(json.dumps(self.ready,indent=2)+'\n');print('READY',self.v,self.ready,flush=True)
    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:self.proc.stdin.close()
                except (BrokenPipeError,OSError):pass
                try:self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:self.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
            self.proc.stdout.close();self.stderr.close();self.proc=None


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',type=int,choices=list(CASE_DATA),default=[64,32,16])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--pre-sweeps',type=int,default=1);parser.add_argument('--post-sweeps',type=int,default=1);parser.add_argument('--omega',type=float,default=1.)
    parser.add_argument('--inner-rtol',type=float,default=1e-8);parser.add_argument('--inner-max-visits',type=int,default=1000)
    parser.add_argument('--max-cycles',type=int,default=500);parser.add_argument('--timeout',type=float,default=600)
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args(argv);args.output_dir=args.output_dir.resolve()
    if args.plot_only:
        metadata=json.loads((args.output_dir/'metadata.json').read_text())
        args=SimpleNamespace(**{**vars(args),**metadata['arguments'],'output_dir':args.output_dir})
        rows=[json.loads(z) for z in (args.output_dir/'records.jsonl').read_text().splitlines()];summary=summarize(args,rows);figures(args,rows,summary);report(args,summary);return
    if not args.executable or not args.executable.is_file():parser.error('supply --executable')
    args.executable=args.executable.resolve()
    if args.repeats<1 or args.max_cycles<1 or args.inner_max_visits<1 or len(set(args.cases))!=len(args.cases) or min(args.pre_sweeps,args.post_sweeps)<0 or args.pre_sweeps+args.post_sweeps==0 or not 0<args.omega<2 or not 0<args.inner_rtol<1 or not(args.timeout>0 and math.isfinite(args.timeout)):parser.error('invalid numerical or repeat settings')
    args.output_dir.mkdir(parents=True,exist_ok=True);stream=(args.output_dir/'records.jsonl').open('x');rows=[];server=None;status='running';failure=None;start=time.monotonic()
    try:
        for v in args.cases:
            server=Server(args,v);server.start()
            requests=[('W',0,'warmup')]
            for repeat in range(args.repeats):
                order=MODES[repeat%3:]+MODES[:repeat%3];requests.extend((mode,repeat,'timing') for mode in order)
            for mode,repeat,phase in requests:
                ident=f'v{v}_{mode}_{phase}_{repeat}';before=time.monotonic();server.proc.stdin.write(f'{ident} {mode} {args.max_cycles} {args.timeout}\n');server.proc.stdin.flush();row=server.read(args.timeout+120)
                if row.get('id')!=ident or row.get('mode')!=mode:raise RuntimeError('wrong diagnostic response')
                row.update(voxels=v,cap=CASE_DATA[v][0],states=server.ready['states'],first_coarse_states=server.ready['first_coarse_states'],setup_s=server.ready['setup_s'],phase=phase,repeat=repeat,request_start_s=before,request_end_s=time.monotonic(),timing_isolated=True)
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush();(server.folder/(ident+'.json')).write_text(json.dumps(row)+'\n')
                validate(row,args.inner_rtol)
                print(f'v={v} {mode} phase={phase} converged={row["converged"]} outer={row["iterations"]} coarse_visits={row["first_coarse_visits"]} coarse_relres={row["coarse_max_relative_residual"]} solve={row["solve_s"]:.3f}s elapsed={time.monotonic()-start:.1f}s',flush=True)
                if phase=='warmup' and not row['converged']:raise RuntimeError('reference W warmup failed')
            server.close();server=None;summarize(args,rows)
        status='complete'
    except BaseException as exc:
        status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';failure=type(exc).__name__+': '+str(exc);raise
    finally:
        if server:server.close()
        stream.close();arguments={k:v for k,v in vars(args).items() if k not in ['executable','output_dir','plot_only']}
        (args.output_dir/'metadata.json').write_text(json.dumps(dict(status=status,failure=failure,arguments=arguments,executable=str(args.executable),executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),elapsed_s=time.monotonic()-start,platform=platform.platform(),host=platform.node(),solver_threads=1,full_tolerance=1e-9,inner_solver='existing W-cycle repeated on first-coarse equation only; true L1 residual stopping',timing='serial, shared hierarchy, rotated mode order; diagnostic coarse residual checks included',all_runs_converged=status=='complete' and all(x['converged'] for x in rows)),indent=2)+'\n')
    summary=summarize(args,rows);figures(args,rows,summary);report(args,summary)
    print('COMPLETE',args.output_dir,flush=True)
    for x in summary:print(x['voxels'],x['mode'],'cycles',x['outer_cycles'],'median_s',x['median_solve_s'],'speedup_vs_W',x['speedup_vs_W'],flush=True)


if __name__=='__main__':
    def terminate(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:main()
    except KeyboardInterrupt:raise SystemExit(130)
