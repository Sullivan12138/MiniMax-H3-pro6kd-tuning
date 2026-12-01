exec(open('/profile/bench_sage_fp8.py').read().split('res=')[0])
ref=call('flash');out=call('sage')
for start,stop in [(0,37730),(37730,37760)]:
 r=ref[start:stop].float();o=out[start:stop].float();d=o-r
 print(start,stop,'relative_l2',(d.norm()/r.norm()).item(),'rmse',d.square().mean().sqrt().item(),'max_abs',d.abs().max().item())
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:out=call('sage')
p.export_chrome_trace('/profile/sage_fp8_trace.json')
events=json.load(open('/profile/sage_fp8_trace.json'))['traceEvents']
names=list(dict.fromkeys(e['name'] for e in events if e.get('cat')=='kernel'))
json.dump(names,open('/profile/sage_fp8_kernels.json','w'),indent=2)
print('\n'.join(n for n in names if 'attn' in n.lower()))
