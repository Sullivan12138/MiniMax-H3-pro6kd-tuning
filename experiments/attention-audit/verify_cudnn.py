exec(open('/profile/bench_cudnn.py').read().split('result=')[0])
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
 out=call(SDPBackend.CUDNN_ATTENTION)
torch.cuda.synchronize()
p.export_chrome_trace('/profile/cudnn_verify_trace.json')
t=json.load(open('/profile/cudnn_verify_trace.json'))['traceEvents']
names=[e['name'] for e in t if e.get('cat')=='kernel']
json.dump(names,open('/profile/cudnn_kernel_names.json','w'),indent=2)
print('\n'.join(names))
