import csv,itertools,os,pathlib,random,subprocess,time,sys
root=pathlib.Path(sys.argv[1]).resolve(); out=pathlib.Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
cpu=int(os.environ.get('CPU','0'))
if cpu not in os.sched_getaffinity(0): raise RuntimeError('CPU 0 unavailable')
def run(arm,seed):
 env=dict(os.environ,LD_LIBRARY_PATH=str(root/('candidate' if arm=='C' else 'stock')),LC_ALL='C')
 p=subprocess.run(['taskset','-c',str(cpu),str(root/'fallback'),'bench',str(seed)],env=env,text=True,capture_output=True,check=True,timeout=120)
 rows=list(csv.reader(p.stdout.splitlines())); d={r[0]:(float(r[1]),r[2]) for r in rows}
 if len(rows)!=2 or set(d)!={'small_mixed','guard_equal_n255_k64'}: raise RuntimeError('bad workload roster')
 return d
for i in range(8): run('A' if i%2==0 else 'C',0x719000+i)
print('warmups complete',flush=True)
rng=random.Random('nms-fallback-confirm-20261129')
with (out/'timing.csv').open('w',newline='') as f, (out/'schedule.csv').open('w',newline='') as sf:
 w=csv.writer(f); w.writerow(['comparison','pair','block','order','cpu','seed','case','stock_ns','other_ns','digest_match','utc_ns'])
 sw=csv.writer(sf); sw.writerow(['block','pair','first','second','third','seed'])
 for block in range(20):
  orders=list(itertools.permutations('ABC'));rng.shuffle(orders)
  for j,order in enumerate(orders):
   pair=block*6+j; seed=0x730000+113*pair; sw.writerow([block,pair,*order,seed]); sf.flush()
   values={arm:run(arm,seed) for arm in order}
   for comparison,other in [('aa','B'),('ab','C')]:
    for case,(a,d) in values['A'].items():
     b,e=values[other][case]; w.writerow([comparison,pair,block,'AB' if order.index('A')<order.index(other) else 'BA',cpu,seed,case,a,b,d==e,time.time_ns()])
   f.flush()
  print('block',block+1,'/20',flush=True)
