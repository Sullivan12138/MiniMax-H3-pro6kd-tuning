import json,glob,collections,csv,statistics
rows=[]
for f in glob.glob('rank*.jsonl'):
 for line in open(f):
  x=json.loads(line)
  for e in x['events']:
   layer,kind=e['name'].split('/',1)
   rows.append(dict(rank=x['rank'],step=x['step'],layer=layer,kind=kind,ms=e['ms']))
with open('per_layer.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=['rank','step','layer','kind','ms']);w.writeheader();w.writerows(rows)
agg=collections.defaultdict(list)
for r in rows:agg[(r['rank'],r['layer'],r['kind'])].append(r['ms'])
with open('layer_summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['rank','layer','kind','calls','mean_ms','median_ms','total_ms'])
 for k,v in sorted(agg.items()):w.writerow([*k,len(v),statistics.mean(v),statistics.median(v),sum(v)])
byrank={}
for rank in range(8):
 rr=[r for r in rows if r['rank']==rank]
 totals=collections.Counter()
 for r in rr:
  k=r['kind']
  if k.startswith('layer:'):cat='blocks_total'
  elif k.startswith('attention_total:'):cat='attention_inclusive'
  elif k=='attention_kernel_path':cat='attention_compute'
  elif k.startswith('mlp_total:'):cat='mlp_inclusive'
  elif k=='_usp_input_all_to_all_packed_qkv':cat='input_exchange'
  elif k=='_usp_output_all_to_all':cat='output_exchange'
  elif k.startswith('gemm_module:'):cat='gemm_modules_nested'
  else:continue
  totals[cat]+=r['ms']/1000
 byrank[rank]=totals
result={'requests':{},'seconds_by_rank':byrank}
for d in ['warmup','baseline','measured']:
 try:result['requests'][d]=json.load(open(d+'/status.json'))
 except:pass
json.dump(result,open('summary.json','w'),indent=2)
print(json.dumps(result,indent=2))
