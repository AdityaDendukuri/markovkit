from pathlib import Path
from decimal import Decimal, localcontext
import csv,json,math,tarfile,io
root=Path(__file__).resolve().parent;rows=list(csv.DictReader((root/'summary.csv').open()))

def solve(lower,diag,upper,b):
 d=diag.copy();x=b.copy()
 for i in range(1,len(x)):
  multiplier=lower[i]/d[i-1];d[i]-=multiplier*upper[i-1];x[i]-=multiplier*x[i-1]
 x[-1]/=d[-1]
 for i in range(len(x)-2,-1,-1):x[i]=(x[i]-upper[i]*x[i+1])/d[i]
 return x

selected=[]
for r in rows:
 normal=(r['model'] in ['linear','schlogl','rare'] and int(r['cap']) in [2,40,80,112] and float(r['shift']) in [.5,.2,.05] and float(r['rate_scale'])==1.)
 stress=(r['model'] in ['linear','schlogl','rare'] and int(r['cap']) in [80,512] and float(r['shift']) in [1e-10,1e-14] and int(r['rhs'])==0)
 if normal or stress:selected.append(r)
results=[]
data_cache={}
with tarfile.open(root/'case_vectors.tar.gz','r:gz') as archive:
 for r in selected:
  content=archive.extractfile(r['case_file']).read().decode()
  data_cache[r['case_file']]=list(csv.DictReader(io.StringIO(content)))
with localcontext() as ctx:
 ctx.prec=100
 for r in selected:
  data=data_cache[r['case_file']]
  convert=lambda key:[Decimal.from_float(float(x[key])) for x in data]
  l,d,u,b=map(convert,['lower','diag','upper','rhs']);ref=solve(l,d,u,b)
  finite=all(math.isfinite(float(x['thomas'])) for x in data)
  result={k:r[k] for k in ['model','cap','shift','rate_scale','rhs','case_file']}
  result['finite_double_solution']=finite
  if finite:
   actual=convert('thomas')
   result['relative_forward_error_stored_matrix']=float(sum(abs(x-y) for x,y in zip(actual,ref))/max(sum(abs(x) for x in ref),Decimal('1e-10000')))
   eta=Decimal(0)
   for i in range(len(actual)):
    image=d[i]*actual[i];denom=abs(b[i])+abs(image)
    if i>0:image+=l[i]*actual[i-1];denom+=abs(l[i]*actual[i-1])
    if i+1<len(actual):image+=u[i]*actual[i+1];denom+=abs(u[i]*actual[i+1])
    if denom:eta=max(eta,abs(b[i]-image)/denom)
   result['componentwise_backward_error_100_digit']=float(eta)
  lt=[Decimal(0)]+u[:-1];ut=l[1:]+[Decimal(0)]
  column_inverse_sums=solve(lt,d,ut,[Decimal(1)]*len(d))
  norm=max(abs(d[i])+(abs(u[i-1]) if i else 0)+(abs(l[i+1]) if i+1<len(d) else 0) for i in range(len(d)))
  cond=norm*max(abs(x) for x in column_inverse_sums)
  result['condition_number_1']=str(cond)
  if r['model']=='linear':
   scale=Decimal.from_float(float(r['rate_scale']));shift=Decimal.from_float(float(r['shift']))
   intended_diag=[shift+2*scale+i*scale for i in range(len(d))]
   intended=solve(l,intended_diag,u,b)
   result['intended_solution_mass']=str(sum(intended))
   result['stored_matrix_solution_mass']=str(sum(ref))
   result['relative_matrix_assembly_effect']=str(sum(abs(x-y) for x,y in zip(ref,intended))/max(sum(abs(x) for x in intended),Decimal('1e-10000')))
  results.append(result)
(root/'high_precision.json').write_text(json.dumps(results,indent=2)+'\n')
normal=[x for x in results if x['model'] in ['linear','schlogl','rare'] and float(x['shift'])>=.05]
print('high_precision_cases',len(results),'normal_cases',len(normal))
print('normal_max_forward_error',max(x['relative_forward_error_stored_matrix'] for x in normal))
print('normal_max_backward_error',max(x['componentwise_backward_error_100_digit'] for x in normal))
print('normal_max_condition_1',max(float(x['condition_number_1']) for x in normal))
for x in results:
 if (x['model']=='linear' and int(x['cap'])==2 and float(x['shift'])==.5 and int(x['rhs'])==0) or (x['model']=='linear' and int(x['cap'])==512 and float(x['rate_scale'])==1e6 and float(x['shift'])==1e-10):print(json.dumps(x,indent=2))
