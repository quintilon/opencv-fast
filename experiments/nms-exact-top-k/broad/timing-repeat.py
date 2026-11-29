import csv, itertools, os, pathlib, random, subprocess, sys
root=pathlib.Path(sys.argv[1]).resolve()
out=pathlib.Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)
cpu=int(os.environ.get('CPU', '0'))
if cpu not in os.sched_getaffinity(0): raise RuntimeError('CPU 0 unavailable')
exe=str(root/'driver')
def run(arm, seed):
    env=dict(os.environ,LD_LIBRARY_PATH=str(root/('candidate' if arm=='C' else 'stock')),LC_ALL='C')
    p=subprocess.run(['taskset','-c',str(cpu),exe,'bench',str(seed)],env=env,text=True,capture_output=True,check=True,timeout=120)
    rows=list(csv.reader(p.stdout.splitlines()))
    values={r[0]:(float(r[1]),r[2]) for r in rows}
    if len(rows)!=len(values) or not values: raise RuntimeError('empty or duplicate workload')
    return values
for i in range(8):
    run('A' if i%2==0 else 'C', 0x501000+i)
print('warmups complete',flush=True)
rng=random.Random('nms-repeat-triplets-20261129')
with (out/'timing-repeat.csv').open('w',newline='') as f, (out/'timing-repeat-schedule.csv').open('w',newline='') as sf:
    w=csv.writer(f); w.writerow(['comparison','pair','order','cpu','seed','case','stock_ns','other_ns','digest_match'])
    sw=csv.writer(sf); sw.writerow(['block','pair','first','second','third','seed'])
    for block in range(6):
        permutations=list(itertools.permutations('ABC')); rng.shuffle(permutations)
        for j,order in enumerate(permutations):
            pair=6*block+j; seed=0x620000+113*pair; sw.writerow([block,pair,*order,seed]); sf.flush()
            values={arm:run(arm,seed) for arm in order}
            if not (values['A'].keys()==values['B'].keys()==values['C'].keys()): raise RuntimeError('workload mismatch')
            for comparison,other in [('aa','B'),('ab','C')]:
                for case,(a,d) in values['A'].items():
                    b,e=values[other][case]
                    w.writerow([comparison,pair,'AB' if order.index('A')<order.index(other) else 'BA',cpu,seed,case,a,b,d==e])
            f.flush(); print('triplet',pair+1,'/36',flush=True)
