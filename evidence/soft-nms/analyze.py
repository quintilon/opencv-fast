"""Reduce round-matched pairs, retaining all settings, directions and raw batches."""
import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path
import sys

root=Path(__file__).resolve().parent/'results'
names=['name','n','k','cutoff','method']
cols=['stock_us','candidate_us','paired_speedup','ratio_p10','ratio_p90','median_ci_lo','median_ci_hi','delta_us','selected']
def summary(file,expected=21):
    rows=defaultdict(lambda:defaultdict(dict))
    with file.open() as f:
        for r in csv.DictReader(f):
            group=tuple(r[k] for k in names)
            rr=rows[group][int(r['round'])]
            assert r['variant'] not in rr
            rr[r['variant']]=r
    values={}
    for group, pairs in rows.items():
        assert set(pairs)==set(range(expected)),(file,group,len(pairs))
        ratios=[]; a=[]; b=[]
        for i in sorted(pairs):
            before=pairs[i]['stock']; after=pairs[i]['candidate']
            assert all(before[k]==after[k] for k in ('seed','iterations','selected'))
            assert before['order']!=after['order']
            a.append(float(before['us'])); b.append(float(after['us']))
            ratios.append(a[-1]/b[-1])
        ratios.sort()
        values[group]=[stats.median(a),stats.median(b),stats.median(ratios),ratios[2],ratios[-3],
                       ratios[5],ratios[-6],stats.median([x-y for x,y in zip(b,a)]),float(before['selected'])]
    return values
if __name__=='__main__':
    tags=sys.argv[1:] or ['primary','holdout','upstream','historical']
    all_s=[summary(root/(tag+'.csv')) for tag in tags]
    assert all(len(v)==118 and set(v)==set(all_s[0]) for v in all_s)
    for tag,s in zip(tags,all_s):
        real=[v[2] for k,v in s.items() if k[0].startswith('data_')]
        print(tag,len(s),'settings, speedup point estimates below parity',sum(v[2]<1 for v in s.values()))
        print('Trace settings',len(real),'range',min(real),max(real),'median',stats.median(real))
        for k,v in sorted(s.items(),key=lambda item:item[1][2])[:7]:
            print('/'.join(k),'factor %.3f [%.3f, %.3f], delta %+.4f us'%(v[2],v[5],v[6],v[7]))
    with (root/'summary.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow(names+[tag+'_'+c for tag in tags for c in cols])
        for k in all_s[0]:
            out.writerow([*k,*['%.9g'%v for s in all_s for v in s[k]]])
    if len(tags)>1:
        print('Linked fork below parity on both seeds with both interval upper bounds below one')
        for k,a in all_s[0].items():
            b=all_s[1][k]
            if max(a[6],b[6])<1:
                print('/'.join(k), '%.3f %.3f  delta_us %.3f, %.3f'%(a[2],b[2],a[7],b[7]))
