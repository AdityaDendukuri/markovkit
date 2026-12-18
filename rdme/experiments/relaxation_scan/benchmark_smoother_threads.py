#!/usr/bin/env python3
"""Compare original serial and dependency-scheduled threaded smoothing at 1e-9."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import selectors
import signal
import statistics
import subprocess
import time

CASE_DATA={64:(4,4),32:(6,4),16:(10,8)}
DEFAULT_SETTINGS={64:[('V',1,1,1.),('W',1,1,1.)],32:[('V',1,1,.99),('W',1,1,1.)],16:[('V',1,1,1.26),('W',1,1,1.11)]}


def configuration(row):
    return (row['voxels'],row['pre_sweeps'],row['post_sweeps'],row['cycles'],round(row['omega']*100))


def assert_same(reference,row):
    if row['fingerprint']!=reference['fingerprint']:
        raise RuntimeError(f"full-vector fingerprint changed between thread counts: {row['id']}")
    if row['iterations']!=reference['iterations'] or row['error_bound']!=reference['error_bound']:
        raise RuntimeError(f"convergence result changed between thread counts: {row['id']}")
    if [(z[0],z[1]) for z in row['history']]!=[(z[0],z[1]) for z in reference['history']]:
        raise RuntimeError(f"residual history changed between thread counts: {row['id']}")


class Server:
    def __init__(self,args,voxels,threads,folder):
        self.args=args;self.voxels=voxels;self.threads=threads;self.folder=folder
        self.proc=None;self.stderr=None;self.ready=None

    def start(self):
        self.folder.mkdir(parents=True,exist_ok=True)
        self.stderr=(self.folder/'server.log').open('w')
        cap,initial=CASE_DATA[self.voxels]
        # Bound idle spinning between serial sections while keeping short
        # synchronization waits active. LLVM and GNU honor their own controls.
        # https://openmp.llvm.org/design/Runtimes.html#kmp-blocktime
        # https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1',
             'OMP_NUM_THREADS':'1','OMP_DYNAMIC':'FALSE','OMP_WAIT_POLICY':'ACTIVE','KMP_BLOCKTIME':'1','GOMP_SPINCOUNT':'300000','OMP_PROC_BIND':'close','OMP_PLACES':'cores'}
        start=time.monotonic()
        self.proc=subprocess.Popen([str(self.args.executable),str(self.voxels),str(cap),str(initial),
                                    '--smoother-threads',str(self.threads),'--parallel-min-rows',str(self.args.parallel_min_rows)],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1,env=env)
        self.ready=self.read(600)
        self.startup=time.monotonic()-start
        if self.ready.get('smoother_threads')!=self.threads or self.ready.get('supplied_threads')!=self.threads:
            raise RuntimeError('rebuild batch_error_scan; requested OpenMP team was not supplied')
        if self.threads>1 and self.ready.get('parallel_blocks',0)==0:
            raise RuntimeError('no population blocks were scheduled; lower --parallel-min-rows for a small validation case')
        (self.folder/'setup.json').write_text(json.dumps({**self.ready,'startup_wall_s':self.startup},indent=2)+'\n')
        print('READY',self.voxels,'threads',self.threads,self.ready,flush=True)

    def read(self,timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout,selectors.EVENT_READ)
            if not selector.select(timeout):
                raise RuntimeError(f'timed out waiting for batch solver: {self.folder}')
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError(f'batch solver stopped: {self.folder/"server.log"}')
        return json.loads(line)

    def solve(self,setting,repeat,phase):
        cycle,pre,post,omega=setting;visits=1 if cycle=='V' else 2;weight=round(100*omega)
        ident=f'v{self.voxels}_t{self.threads}_pre{pre}_post{post}_{cycle}_w{weight:03d}_{phase}_{repeat}'
        request_start=time.monotonic()
        self.proc.stdin.write(f'{ident} {pre} {post} {visits} {weight} 500 {self.args.timeout}\n');self.proc.stdin.flush()
        row=self.read(self.args.timeout+120)
        if row.get('id')!=ident:raise RuntimeError('unexpected batch response')
        row.update(voxels=self.voxels,cap=CASE_DATA[self.voxels][0],initial=CASE_DATA[self.voxels][1],
                   phase=phase,repeat=repeat,states=self.ready['states'],threads=self.threads,
                   setup_s=self.ready['setup_s'],startup_wall_s=self.startup,
                   request_start_s=request_start,request_end_s=time.monotonic(),timing_isolated=True)
        return row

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


def settings_for(args):
    result={v:list(DEFAULT_SETTINGS[v]) for v in args.cases}
    if args.settings:
        selected=json.loads(args.settings.read_text())
        for v in args.cases:
            rows=[x for x in selected if int(x['voxels'])==v]
            result[v]=[]
            for cycle in args.cycles:
                group=[x for x in rows if x['cycle']==cycle]
                if len(group)!=1:raise ValueError(f'settings must contain each requested cycle selection for {v} voxels')
                x=group[0]
                if 'cap' in x and int(x['cap'])!=CASE_DATA[v][0]:raise ValueError('settings population cap does not match the benchmark case')
                pre=x.get('pre_sweeps',x.get('sweeps'));post=x.get('post_sweeps',x.get('sweeps'));w=float(x['weight'])
                if pre not in range(4) or post not in range(4) or pre+post==0 or not 0<w<2 or abs(w-round(w*100)/100)>1e-10:
                    raise ValueError('invalid sweep counts or non-hundredth damping weight in settings')
                result[v].append((cycle,pre,post,w))
    return {v:[x for x in values if x[0] in args.cycles] for v,values in result.items()}


def summarize(args,rows):
    summary=[]
    for voxels in args.cases:
        for cycle in args.cycles:
            for threads in args.threads:
                group=[x for x in rows if x['voxels']==voxels and x['threads']==threads and x['phase']=='timing' and x['cycles']==(1 if cycle=='V' else 2)]
                if len(group)!=args.repeats:continue
                x=group[0]
                summary.append(dict(voxels=voxels,cap=x['cap'],states=x['states'],cycle=cycle,
                    pre_sweeps=x['pre_sweeps'],post_sweeps=x['post_sweeps'],weight=x['omega'],threads=threads,
                    observed_threads=max(z['observed_smoother_threads'] for z in group),
                    parallel_blocks=x['parallel_blocks'],peak_rss_bytes=max(z['rss_bytes'] for z in group),iterations=x['iterations'],repeats=len(group),
                    median_solve_s=statistics.median(z['solve_s'] for z in group),
                    min_solve_s=min(z['solve_s'] for z in group),max_solve_s=max(z['solve_s'] for z in group),
                    setup_s=x['setup_s'],median_setup_plus_solve_s=statistics.median(z['solve_s']+z['setup_s'] for z in group),
                    max_error_bound=max(z['error_bound'] for z in group),fingerprint=x['fingerprint'],
                    timing_ids=[z['id'] for z in group]))
    for x in summary:
        baseline=next((y for y in summary if y['voxels']==x['voxels'] and y['cycle']==x['cycle'] and y['threads']==1),None)
        x['speedup_vs_1_thread']=baseline['median_solve_s']/x['median_solve_s'] if baseline else None
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if summary:
        with (args.output_dir/'summary.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=[k for k in summary[0] if k!='timing_ids'],extrasaction='ignore');writer.writeheader();writer.writerows(summary)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',type=int,choices=list(CASE_DATA),default=[64,32,16])
    parser.add_argument('--threads',nargs='+',type=int,default=[1,8])
    parser.add_argument('--cycles',nargs='+',choices=['V','W'],default=['V','W'])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--parallel-min-rows',type=int,default=65536)
    parser.add_argument('--timeout',type=float,default=600)
    parser.add_argument('--settings',type=Path,help='optional selections.json from an asymmetric or symmetric scan')
    args=parser.parse_args(argv);args.executable=args.executable.resolve();args.output_dir=args.output_dir.resolve()
    if not args.executable.is_file() or not os.access(args.executable,os.X_OK):parser.error('executable not found')
    if 1 not in args.threads or len(set(args.threads))!=len(args.threads) or any(t<1 or t>64 for t in args.threads):parser.error('thread counts must be distinct, in 1..64, and include 1')
    if len(set(args.cases))!=len(args.cases) or len(set(args.cycles))!=len(args.cycles) or args.repeats<1 or args.parallel_min_rows<1 or not (args.timeout>0 and math.isfinite(args.timeout)):parser.error('invalid case/repeat/minimum-row/timeout arguments')
    settings=settings_for(args);args.output_dir.mkdir(parents=True,exist_ok=True)
    stream=(args.output_dir/'records.jsonl').open('x');rows=[];server=None;start=time.monotonic();status='running';failure=None
    try:
        for case_index,voxels in enumerate(args.cases):
            order=args.threads if case_index%2==0 else list(reversed(args.threads))
            for threads in order:
                server=Server(args,voxels,threads,args.output_dir/f'v{voxels}_threads{threads}');server.start()
                requests=[(('W',1,1,1.),0,'warmup')]
                for repeat in range(args.repeats):
                    configs=settings[voxels] if repeat%2==0 else list(reversed(settings[voxels]))
                    requests.extend((config,repeat,'timing') for config in configs)
                for setting,repeat,phase in requests:
                    row=server.solve(setting,repeat,phase);rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                    (server.folder/(row['id']+'.json')).write_text(json.dumps(row)+'\n')
                    print(f'v={voxels} threads={threads} phase={phase} {setting[0]}({setting[1]},{setting[2]}) w={setting[3]:.2f} cycles={row["iterations"]} solve={row["solve_s"]:.3f}s elapsed={time.monotonic()-start:.1f}s',flush=True)
                    if not row['converged'] or not row['error_bound']<1e-9:raise RuntimeError(f'solve failed the common tolerance: {row["id"]}')
                    if row['observed_smoother_threads']!=threads:raise RuntimeError('actual smoother thread count differs from requested count')
                    if row['l1_difference'] is None or row['l1_difference']>row['agreement_bound']+1e-12:raise RuntimeError('solution disagrees with the case reference')
                server.close();server=None
            reference={configuration(x):x for x in rows if x['voxels']==voxels and x['threads']==1}
            for row in [x for x in rows if x['voxels']==voxels]:assert_same(reference[configuration(row)],row)
            summarize(args,rows)
            print('VERIFIED',voxels,'identical solution fingerprints, cycle counts, and residual histories',flush=True)
        status='complete'
    except BaseException as exc:
        status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';failure=type(exc).__name__+': '+str(exc);raise
    finally:
        if server:server.close()
        stream.close()
        (args.output_dir/'metadata.json').write_text(json.dumps(dict(status=status,failure=failure,elapsed_s=time.monotonic()-start,
            executable=str(args.executable),executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),
            cases=args.cases,cycles=args.cycles,threads=args.threads,repeats=args.repeats,tolerance=1e-9,max_cycles=500,
            parallel_min_rows=args.parallel_min_rows,settings=settings,host=platform.node(),platform=platform.platform(),logical_cpus=os.cpu_count(),
            parallel_storage='sparse rows copied in forward execution order; coefficient and row-summation order preserved',
            setup_definition='hierarchy/factor/schedule construction only; process/runtime startup and random-error diagnostic setup excluded',
            timing='one active solver process; thread-group order alternates by case; V/W order alternates by repeat; one original W warmup per process',
            method='only structured ILU triangular rows are scheduled in parallel; matrix products, residual reductions, transfers, coarse solves unchanged',
            affinity='OMP_PROC_BIND=close; OMP_PLACES=cores; BLAS/MKL/Accelerate one thread',
            openmp_waiting='OMP_WAIT_POLICY=ACTIVE; KMP_BLOCKTIME=1 ms (LLVM); GOMP_SPINCOUNT=300000 (GNU)',
            verification='bit-identical full-vector fingerprints, iterations, and residual histories across requested thread counts'),indent=2)+'\n')
    print('COMPLETE',args.output_dir,flush=True)
    for row in summarize(args,rows):print(f'{row["voxels"]} voxels {row["cycle"]} {row["threads"]} threads: {row["median_solve_s"]:.3f}s, speedup {row["speedup_vs_1_thread"]:.2f}x',flush=True)


if __name__=='__main__':
    def terminate(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:main()
    except KeyboardInterrupt:raise SystemExit(130)
