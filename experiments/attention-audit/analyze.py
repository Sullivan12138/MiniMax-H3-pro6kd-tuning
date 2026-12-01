import json,csv,collections
trace=json.load(open('trace-rank0.json'))['traceEvents']
cpu={e.get('args',{}).get('External id'):e for e in trace if e.get('cat')=='cpu_op'}
scopes=[e for e in trace if e.get('cat')=='user_annotation' and e['name'].startswith('blocks.') and e['name'].endswith('.attn')]
kernels=collections.defaultdict(list)
for e in trace:
 if e.get('cat')!='kernel':continue
 c=cpu.get(e.get('args',{}).get('External id'))
 if not c:continue
 parents=[s for s in scopes if s['tid']==c['tid'] and s['ts']<=c['ts']<=s['ts']+s['dur']]
 if parents:kernels[parents[0]['name']].append(e)
rows=[]
for rank in range(8):
 a=json.load(open('audit-rank%d.json'%rank))
 layers=collections.defaultdict(dict)
 for x in a:
  if x['type']!='operation':layers[x['layer']][x['type']]=x
 for layer,st in layers.items():
  b=st['backend_input'];ops=[x for x in a if x['type']=='operation' and x['layer']==layer]
  r=dict(rank=rank,layer=layer,backend=b['backend'],implementation=b['impl'],effective_seq_len=b['max_seqlen'],cu_seqlens_host=str(b['cu_seqlens_host']),local_heads=b['local_heads'],head_dim=b['head_dim'])
  for phase in ['pre_exchange','post_exchange']:
   for q in ['q','k','v']:
    z=st[phase][q]
    for field in ['shape','stride','dtype','contiguous','storage_offset']:r[phase+'_'+q+'_'+field]=str(z[field])
  for op in ['aten.transpose.int','aten.permute.default','aten.copy_.default','aten.clone.default','aten._to_copy.default']:
   r[op]=sum(x['op']==op for x in ops)
  r['cuda_kernels_rank0']=json.dumps(collections.Counter(x['name'] for x in kernels[layer]),ensure_ascii=False) if rank==0 else 'not profiled'
  rows.append(r)
with open('per_layer_attention.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with open('kernel_by_layer.csv','w') as f:
 w=csv.writer(f);w.writerow(['layer','kernel','calls','total_ms'])
 for layer,ks in kernels.items():
  names=collections.defaultdict(list)
  for k in ks:names[k['name']].append(k['dur']/1000)
  for n,v in names.items():w.writerow([layer,n,len(v),sum(v)])
print('rows',len(rows),'kernel layers',len(kernels))
print('main flash total ms',sum(e['dur']/1000 for es in kernels.values() for e in es if 'flash_fwd_kernel' in e['name']))
print('attention copy kernel',collections.Counter(e['name'] for es in kernels.values() for e in es if 'copy' in e['name']))
mem=collections.defaultdict(list)
for e in trace:
 if e.get('cat')!='gpu_memcpy':continue
 c=cpu.get(e.get('args',{}).get('External id'))
 if c:
  for s in scopes:
   if s['tid']==c['tid'] and s['ts']<=c['ts']<=s['ts']+s['dur']:
    mem[s['name']].append(e);break
with open('copy_by_layer.csv','w') as f:
 w=csv.writer(f);w.writerow(['layer','calls','bytes','total_ms'])
 for layer,es in mem.items():w.writerow([layer,len(es),sum(e['args'].get('bytes',0) for e in es),sum(e['dur'] for e in es)/1000])
print('attention DtoD',sum(map(len,mem.values())),'total ms',sum(e['dur'] for es in mem.values() for e in es)/1000)
