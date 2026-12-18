#!/usr/bin/env python3
"""Check isolated timing groups, repeat counts, and rejection of mismatched solutions."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BENCHMARK=Path(__file__).with_name('benchmark_smoother_threads.py')
FAKE='''#!/usr/bin/env python3
import json,os,sys,time
v,cap,initial=map(int,sys.argv[1:4]);threads=int(sys.argv[sys.argv.index('--smoother-threads')+1])
supplied=1 if os.environ.get('WRONG_TEAM') and threads>1 else threads
print(json.dumps(dict(ready=True,states=100,setup_s=.01,smoother_threads=threads,supplied_threads=supplied,parallel_blocks=int(threads>1))),flush=True)
for line in sys.stdin:
 ident,pre,post,cy,w,limit,timeout=line.split();pre,post,cy,w=map(int,[pre,post,cy,w]);iterations=10+cy
 fingerprint=str(v*100000+pre*10000+post*1000+cy*200+w)
 if os.environ.get('WRONG_VECTOR') and threads>1:fingerprint='mismatch'
 solve_s=iterations*.01/threads
 print(json.dumps(dict(id=ident,pre_sweeps=pre,post_sweeps=post,cycles=cy,omega=w/100,iterations=iterations,solve_s=solve_s,error_bound=5e-10,converged=True,timedout=False,l1_difference=0,agreement_bound=1e-9,observed_smoother_threads=threads,parallel_blocks=int(threads>1),rss_bytes=1000*threads,fingerprint=fingerprint,history=[[0,1,0],[iterations,5e-10,solve_s]])),flush=True)
'''


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.exe=self.root/'fake';self.exe.write_text(FAKE);self.exe.chmod(0o755)

    def run_benchmark(self,name,extra=(),env=None):
        output=self.root/name
        p=subprocess.run(['python3',str(BENCHMARK),'--executable',str(self.exe),'--output-dir',str(output),*extra],capture_output=True,text=True,env={**os.environ,**(env or {})},timeout=30)
        return p,output

    def test_serial_groups_repeats_and_speedup(self):
        p,output=self.run_benchmark('good');self.assertEqual(p.returncode,0,p.stderr)
        rows=[json.loads(z) for z in (output/'records.jsonl').read_text().splitlines()]
        ordered=sorted(rows,key=lambda x:x['request_start_s'])
        self.assertTrue(all(x['request_end_s']<=y['request_start_s'] for x,y in zip(ordered,ordered[1:])))
        self.assertEqual(len(rows),42)
        for v,expected in [(64,[1,8]),(32,[8,1]),(16,[1,8])]:
            case=[x for x in rows if x['voxels']==v]
            self.assertEqual([x['threads'] for x in case],[expected[0]]*7+[expected[1]]*7)
        summary=json.loads((output/'summary.json').read_text());self.assertEqual(len(summary),12)
        self.assertTrue(all(x['repeats']==3 for x in summary))
        self.assertTrue(all(x['speedup_vs_1_thread']==x['threads'] for x in summary))
        self.assertEqual(json.loads((output/'metadata.json').read_text())['status'],'complete')

    def test_rejects_changed_vector(self):
        p,output=self.run_benchmark('wrong-vector',extra=['--cases','64'],env={'WRONG_VECTOR':'1'})
        self.assertNotEqual(p.returncode,0)
        self.assertIn('fingerprint changed',p.stderr)
        self.assertEqual(json.loads((output/'metadata.json').read_text())['status'],'failed')

    def test_rejects_unsupplied_team(self):
        p,output=self.run_benchmark('wrong-team',extra=['--cases','64'],env={'WRONG_TEAM':'1'})
        self.assertNotEqual(p.returncode,0)
        self.assertIn('requested OpenMP team was not supplied',p.stderr)
        self.assertEqual(json.loads((output/'metadata.json').read_text())['status'],'failed')


if __name__=='__main__':unittest.main()
