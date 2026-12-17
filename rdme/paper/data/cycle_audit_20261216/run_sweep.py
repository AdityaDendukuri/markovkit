from pathlib import Path
import subprocess,json,os,hashlib,csv,time
root=Path('/private/tmp/rdme_audit_20261216');exe=root/'build/rdme_sweep_damped'
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
for case,opts in [('schlogl',['--cells','4','--cap','40','--initial','8','--shift','.05']),('spatial',['--cells','1024','--cap','2','--initial','2','--linear','1','--shift','.5'])]:
 for omega in [.8,.5]:
  prefix=root/f'sweep_{case}_omega{str(omega).replace(".","p")}'
  command=[str(exe),'--cycles','1','--sweeps','2','--omega',str(omega),'--smoother','gs','--method','mg','--max-iterations','1000','--tolerance','1e-9','--history',str(prefix)+'_history.csv',*opts]
  start=time.perf_counter()
  with prefix.with_suffix('.csv').open('w') as stdout,prefix.with_suffix('.log').open('w') as stderr:
   status=subprocess.run(command,stdout=stdout,stderr=stderr,env=env,timeout=180).returncode
  meta={'command':command,'damping_application':'whole Gauss-Seidel sweep','executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'status':status,'wall_s':time.perf_counter()-start}
  prefix.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
  with prefix.with_suffix('.csv').open() as f:row=list(csv.DictReader(f))[-1]
  print(case,omega,row['iterations'],row['residual_l1_bound'],row['solve_s'],row['converged'],flush=True)
