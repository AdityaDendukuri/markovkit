#!/usr/bin/env python3
"""Verify unchanged serial results and exact 1/8-thread smoothing on small systems."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

SETTINGS=[(1,1,2,100),(2,2,1,130),(3,3,2,110),(0,2,1,120),(1,3,1,90),(3,1,2,110),(3,0,1,100)]


def signatures(rows):
    return [(x['fingerprint'],x['iterations'],x['error_bound'],[(z[0],z[1]) for z in x['history']]) for x in rows]


def batch(executable,case,threads,legacy=False):
    v,cap,initial=case
    settings=[x for x in SETTINGS if not legacy or x[0]==x[1]]
    payload=''.join(f'run{i} {pre} '+('' if legacy else f'{post} ')+f'{cycle} {weight} 500 120\n'
                    for i,(pre,post,cycle,weight) in enumerate(settings))
    if not legacy:payload+='error_random 1 3 1 130 12 120\nrepeat 1 1 2 100 500 120\n'
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1',
         'OMP_NUM_THREADS':'1','OMP_DYNAMIC':'FALSE','OMP_WAIT_POLICY':'ACTIVE','KMP_BLOCKTIME':'1','GOMP_SPINCOUNT':'300000'}
    args=[str(executable),str(v),str(cap),str(initial)]
    if threads is not None:args+=['--smoother-threads',str(threads),'--parallel-min-rows','1']
    p=subprocess.run(args,input=payload,capture_output=True,text=True,env=env,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr)
    rows=[json.loads(z) for z in p.stdout.splitlines()]
    if threads is not None:
        if rows[0].get('supplied_threads')!=threads:raise RuntimeError('requested team was not supplied')
        if any(x.get('observed_smoother_threads')!=threads for x in rows[1:]):raise RuntimeError('smoother did not execute with requested thread count')
    for row in rows[1:]:
        if row['metric_kind']=='l1_residual_bound':
            if not row['converged'] or not row['error_bound']<1e-9:raise RuntimeError('failed common tolerance')
            if row['l1_difference']>row['agreement_bound']+1e-12:raise RuntimeError('reference disagreement')
    return rows[1:]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--reference-executable',type=Path,help='optional saved pre-change batch solver')
    parser.add_argument('--standalone',type=Path,help='large_fine_damping, for direct full-vector CSV comparisons')
    args=parser.parse_args();args.executable=args.executable.resolve()
    for case in [(4,8,8),(8,4,4),(16,2,2)]:
        one=batch(args.executable,case,1);eight=batch(args.executable,case,8)
        if signatures(one)!=signatures(eight):raise RuntimeError(f'1/8-thread numerical mismatch: {case}')
        if one[0]['fingerprint']!=one[-1]['fingerprint']:raise RuntimeError('parameter reset changed the result')
        if args.reference_executable:
            old=batch(args.reference_executable.resolve(),case,None,True)
            if signatures(old)!=signatures(one[:3]):raise RuntimeError('serial implementation differs from pre-change solver')
        print('PASS',case,'full-vector fingerprints, cycles, and every residual/error value match exactly',flush=True)
    if args.standalone:
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','OMP_NUM_THREADS':'1','OMP_DYNAMIC':'FALSE','OMP_WAIT_POLICY':'ACTIVE','KMP_BLOCKTIME':'1','GOMP_SPINCOUNT':'300000'}
        with tempfile.TemporaryDirectory(prefix='rdme_threads_check_') as folder:
            for pre,post,cycle,weight in [(0,2,1,120),(3,1,2,110)]:
                vectors=[]
                for threads in (1,8):
                    path=Path(folder)/f'pre{pre}_post{post}_t{threads}.csv'
                    cmd=[str(args.standalone.resolve()),'--initial-centers','--check','--cells','4','--cap','8','--initial','8',
                         '--method','mg','--smoother','block-ilu','--cycles',str(cycle),'--pre-sweeps',str(pre),'--post-sweeps',str(post),
                         '--omega',str(weight/100),'--smoother-threads',str(threads),'--parallel-min-rows','1',
                         '--tolerance','1e-9','--max-iterations','500','--state-output',str(path)]
                    p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=180)
                    if p.returncode:raise RuntimeError(p.stderr)
                    row=list(csv.DictReader(p.stdout.splitlines()))[-1]
                    if int(row['observed_smoother_threads'])!=threads:raise RuntimeError('standalone did not execute requested threads')
                    vectors.append(path.read_bytes())
                if vectors[0]!=vectors[1]:raise RuntimeError('actual exported probability vectors differ')
                print(f'PASS ({pre},{post}) actual exported state probabilities are byte-identical',flush=True)
        # The cached full sparse rows must be refreshed when the FSP boundary
        # acquires incoming reaction columns during population-cap expansion.
        with tempfile.TemporaryDirectory(prefix='rdme_threads_growth_') as folder:
            vectors=[];accepted=[]
            for threads in (1,8):
                path=Path(folder)/f'adaptive_t{threads}.csv'
                cmd=[str(args.standalone.resolve()),'--initial-centers','--adaptive-fsp','--cells','2','--cap','2','--initial','1',
                     '--linear','1','--method','mg','--smoother','block-ilu','--cycles','2','--sweeps','1','--omega','1.1',
                     '--smoother-threads',str(threads),'--parallel-min-rows','1','--tolerance','1e-9',
                     '--fsp-tolerance','1e-4','--max-iterations','500','--state-output',str(path)]
                p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=180)
                if p.returncode:raise RuntimeError(p.stderr)
                if 'expansions=0' in p.stderr:raise RuntimeError('boundary refresh test did not expand the cap')
                rows=list(csv.DictReader(p.stdout.splitlines()))
                accepted.append([(x['cap'],x['accepted'],x['iterations'],x['residual_l1_bound']) for x in rows])
                vectors.append(path.read_bytes())
            if accepted[0]!=accepted[1] or vectors[0]!=vectors[1]:raise RuntimeError('incremental boundary refresh changed the numerical result')
            print('PASS population-cap expansion/reuse preserves byte-identical probability vectors and solve histories',flush=True)
    print('All method-preservation checks passed',flush=True)


if __name__=='__main__':
    main()
