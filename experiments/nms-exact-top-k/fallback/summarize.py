import csv,json,random,statistics,collections,pathlib
p=pathlib.Path(__file__).resolve().parent
with (p/'timing.csv').open(newline='') as f: rows=list(csv.DictReader(f))
with (p/'schedule.csv').open(newline='') as f: schedule=list(csv.DictReader(f))
assert len(rows)==480 and len(schedule)==120 and all(r['digest_match']=='True' for r in rows)
for b in range(20):
    perms={''.join(r[x] for x in ('first','second','third')) for r in schedule if int(r['block'])==b}
    assert len(perms)==6
out={}
for case in ('small_mixed','guard_equal_n255_k64'):
 for comparison in ('aa','ab'):
  subset=[r for r in rows if r['case']==case and r['comparison']==comparison]
  assert len(subset)==120
  blocks=collections.defaultdict(list)
  for r in subset: blocks[int(r['block'])].append(float(r['other_ns'])/float(r['stock_ns']))
  assert len(blocks)==20 and all(len(v)==6 for v in blocks.values())
  med=statistics.median([x for v in blocks.values() for x in v])
  rng=random.Random('fallback-confirm-bootstrap-'+case+'-'+comparison)
  bs=[]
  for _ in range(20000):
   selected=[blocks[rng.randrange(20)] for _ in range(20)]
   bs.append(statistics.median([x for block in selected for x in block]))
  bs.sort(); lower=bs[499]; upper=bs[19499]
  def median_group(field,value):
   return statistics.median(float(r['other_ns'])/float(r['stock_ns']) for r in subset if field(r)==value)
  order={x:median_group(lambda r:r['order'],x) for x in ('AB','BA')}
  stage={str(x):median_group(lambda r:min(int(r['block'])//7,2),x) for x in range(3)}
  stock=statistics.median(float(r['stock_ns']) for r in subset)
  other=statistics.median(float(r['other_ns']) for r in subset)
  out[case+'|'+comparison]={'pairs':120,'stock_median_ns':stock,'other_median_ns':other,'ratio_median':med,'ci95_low':lower,'ci95_high':upper,'upper_one_sided_97_5':upper,'order_medians':order,'stage_medians':stage}
(p/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
