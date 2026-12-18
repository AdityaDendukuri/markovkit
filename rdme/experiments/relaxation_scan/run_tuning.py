#!/usr/bin/env python3
import argparse,csv,hashlib,json,math,os,statistics,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--executable',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--cases',nargs='+',type=int,default=[64,32,16]);p.add_argument('--protocol',choices=['focused','full'],default='focused');p.add_argument('--probe-cycles',type=int,default=12);a=p.parse_args();r=Path(a.output_dir);r.mkdir(parents=True,exist_ok=True)
if (r/'records.jsonl').exists():raise SystemExit('Choose a fresh output directory')
log=(r/'records.jsonl').open('w');env=os.environ.copy();env.update({k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']});allrows=[];selections=[];begin=time.monotonic();families=[(nu,cy) for nu in [1,2,3] for cy in [1,2]];case_data={16:(10,8),32:(6,4),64:(4,4)}
for voxels in a.cases:
 cap,initial=case_data[voxels];folder=r/f'v{voxels}_cap{cap}';folder.mkdir(exist_ok=True);err=(folder/'server.log').open('w');proc=subprocess.Popen([a.executable,str(voxels),str(cap),str(initial)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=env,bufsize=1);ready=json.loads(proc.stdout.readline());(folder/'setup.json').write_text(json.dumps(ready,indent=2));print('READY',voxels,ready,flush=True);probes={};full={};serial=0
 def call(nu,cy,w,limit,phase,repeat=0):
  global serial
  serial+=1;ident=f'{"error_" if phase=="probe" else ""}v{voxels}_n{nu}_{"VW"[cy-1]}_w{w:03d}_{phase}_{repeat}_{serial}';proc.stdin.write(f'{ident} {nu} {cy} {w} {limit} {300 if voxels==16 else 180 if voxels==32 else 90}\n');proc.stdin.flush();line=proc.stdout.readline()
  if not line:raise RuntimeError('batch solver stopped: '+str(folder/'server.log'))
  x=json.loads(line);x.update(voxels=voxels,cap=cap,initial=initial,phase=phase,repeat=repeat,limit=limit,setup_s=ready['setup_s'],states=ready['states']);allrows.append(x);log.write(json.dumps(x)+'\n');log.flush();(folder/f'{ident}.json').write_text(json.dumps(x));print(f'v={voxels} phase={phase} nu={nu} {"VW"[cy-1]} w={w/100:.2f} it={x["iterations"]} metric={x["metric_value"]} time={x["solve_s"]:.3f}s elapsed={time.monotonic()-begin:.1f}s',flush=True);return x
 def predictor(x):
  h=[z for z in x['history'] if z[0]>0 and z[1] is not None and z[1]>0 and math.isfinite(z[1])][-8:]
  if len(h)<4:return math.inf,math.inf
  xx=[z[0] for z in h];yy=[math.log(z[1]) for z in h];mx=statistics.mean(xx);my=statistics.mean(yy);den=sum((v-mx)**2 for v in xx);slope=sum((v-mx)*(y-my) for v,y in zip(xx,yy))/den if den else 0;q=math.exp(slope)
  if q>=1 or not q>0:return math.inf,q
  return (h[-1][2]/h[-1][0])/(-math.log(q)),q
 def probe(nu,cy,w):
  key=(nu,cy,w)
  if key not in probes:
   x=call(nu,cy,w,a.probe_cycles,'probe');prediction,q=predictor(x);x['screen_cost_per_log_reduction']=prediction if math.isfinite(prediction) else None;x['probe_residual_factor']=q if math.isfinite(q) else None;probes[key]=x
  return probes[key]
 def exact(nu,cy,w,phase='verify'):
  key=(nu,cy,w)
  if key not in full:full[key]=call(nu,cy,w,500,phase)
  return full[key]
 try:
  # Establish the same reference vector used for all full-solution comparisons.
  exact(1,2,100,'baseline')
  for nu,cy in families:exact(nu,cy,100,'baseline')
  if a.protocol=='full':
   for w in range(50,200):
    for nu,cy in families:exact(nu,cy,w,'full_scan')
  else:
   coarse=list(range(50,200,10))+[199]
   for w in coarse:
    for nu,cy in families:probe(nu,cy,w)
   for nu,cy in families:
    g=[x for (n,c,w),x in probes.items() if n==nu and c==cy and x['screen_cost_per_log_reduction'] is not None];best=min(g,key=lambda x:x['screen_cost_per_log_reduction']) if g else probes[(nu,cy,100)];center=round(best['omega']*100);lo=max(50,center-5);hi=min(199,center+5)
    for w in range(lo,hi+1):probe(nu,cy,w)
    # Extend a fine window if the best probe is at one of its boundaries.
    for extension in range(2):
     g=[x for (n,c,w),x in probes.items() if n==nu and c==cy and lo<=w<=hi and x['screen_cost_per_log_reduction'] is not None]
     if not g:break
     w=round(min(g,key=lambda x:x['screen_cost_per_log_reduction'])['omega']*100)
     if w==lo and lo>50:newlo=max(50,lo-5);[probe(nu,cy,z) for z in range(newlo,lo)];lo=newlo
     elif w==hi and hi<199:newhi=min(199,hi+5);[probe(nu,cy,z) for z in range(hi+1,newhi+1)];hi=newhi
     else:break
    g=sorted([x for (n,c,w),x in probes.items() if n==nu and c==cy and x['screen_cost_per_log_reduction'] is not None],key=lambda x:x['screen_cost_per_log_reduction'])
    for x in g[:2]:exact(nu,cy,round(x['omega']*100))
   # Check adjacent hundredths using actual full-tolerance solve times.
   for cy in [1,2]:
    candidates=[x for (nu,c,w),x in full.items() if c==cy and x['converged']];best=min(candidates,key=lambda x:x['solve_s']);w=round(best['omega']*100)
    for neighbor in [w-1,w+1]:
     if 50<=neighbor<=199:exact(best['sweeps'],cy,neighbor,'neighbor_verify')
  for cy in [1,2]:
   candidates=[x for (nu,c,w),x in full.items() if c==cy and x['converged']];best=min(candidates,key=lambda x:x['solve_s']);key=(best['sweeps'],cy,round(best['omega']*100));timings=[best]
   for repeat in [1,2]:timings.append(call(key[0],key[1],key[2],500,'timing',repeat))
   assert all(x['converged'] for x in timings)
   selections.append(dict(voxels=voxels,cap=cap,cycle='VW'[cy-1],sweeps=key[0],weight=key[2]/100,iterations=[x['iterations'] for x in timings],median_solve_s=statistics.median(x['solve_s'] for x in timings),min_solve_s=min(x['solve_s'] for x in timings),max_solve_s=max(x['solve_s'] for x in timings),timing_ids=[x['id'] for x in timings]))
  # Repeat the original W(1,1), weight-one baseline, when it is not the tuned winner.
  tuned=next(x for x in selections if x['voxels']==voxels and x['cycle']=='W')
  if (tuned['sweeps'],round(tuned['weight']*100))!=(1,100):
   for repeat in [1,2]:call(1,2,100,500,'baseline_timing',repeat)
  (folder/'probe_estimates.json').write_text(json.dumps(list(probes.values()),indent=2)+'\n')
  (r/'selections.json').write_text(json.dumps(selections,indent=2)+'\n')
 finally:
  proc.stdin.close();code=proc.wait(timeout=30);err.close()
  if code:raise RuntimeError(f'batch process failed: {code}')
log.close();(r/'metadata.json').write_text(json.dumps(dict(protocol=a.protocol,probe_cycles=a.probe_cycles,probe_spacing_coarse=.1,probe_spacing_fine=.01,full_tolerance=1e-9,max_full_cycles=500,cases=a.cases,threads=1,executable=a.executable,executable_sha256=hashlib.sha256(Path(a.executable).read_bytes()).hexdigest(),run_count=len(allrows),elapsed_s=time.monotonic()-begin,method='coupled paper solver; reused hierarchy; fixed physical initial guess on every full solve',probe_metric='weighted random-error norm; deterministic hash initial error with equal energy per population sector',probe_seed=1729,screening='seconds per cycle divided by minus log fitted error factor'),indent=2)+'\n');print('COMPLETE',time.monotonic()-begin,flush=True)
