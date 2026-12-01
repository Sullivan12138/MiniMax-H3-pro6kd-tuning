import torch,json,time,statistics,traceback
from torch.nn.attention import sdpa_kernel,SDPBackend
torch.set_grad_enabled(False)
torch.manual_seed(1000)
device='cuda:0'
base=torch.randn((37760,7,3,128),device=device,dtype=torch.bfloat16)
q,k,v=base[:,:,0,:],base[:,:,1,:],base[:,:,2,:]
def call(backend,contiguous=False):
 with sdpa_kernel(backend):
  out=[]
  for start,stop in [(0,37730),(37730,37760)]:
   qs,ks,vs=[x[start:stop].unsqueeze(0).transpose(1,2) for x in (q,k,v)]
   if contiguous:qs,ks,vs=[x.contiguous() for x in (qs,ks,vs)]
   out.append(torch.nn.functional.scaled_dot_product_attention(qs,ks,vs,is_causal=False,dropout_p=0.0,scale=128**-0.5).transpose(1,2).squeeze(0))
  return torch.cat(out,dim=0)
result={'torch':torch.__version__,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(),'shape':list(q.shape),'stride':list(q.stride()),'input':'synthetic BF16 normal random, same interleaved strides; not captured model activations','warmup':10,'iterations':30,'results':{}}
ref=call(SDPBackend.FLASH_ATTENTION);torch.cuda.synchronize()
for label,backend,cont in [('flash',SDPBackend.FLASH_ATTENTION,False),('cudnn',SDPBackend.CUDNN_ATTENTION,False),('cudnn_contiguous_including_copy',SDPBackend.CUDNN_ATTENTION,True)]:
 try:
  for i in range(10):out=call(backend,cont)
  torch.cuda.synchronize()
  pairs=[]
  for i in range(30):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
   a.record();out=call(backend,cont);b.record();pairs.append((a,b))
  torch.cuda.synchronize()
  ms=[a.elapsed_time(b) for a,b in pairs]
  diff=(out.float()-ref.float()); rf=ref.float()
  result['results'][label]={'median_ms':statistics.median(ms),'mean_ms':statistics.mean(ms),'min_ms':min(ms),'max_ms':max(ms),'max_abs_error':diff.abs().max().item(),'rmse':diff.square().mean().sqrt().item(),'relative_l2':(diff.norm()/rf.norm()).item()}
  print(label,result['results'][label],flush=True)
 except Exception as e:
  result['results'][label]={'error':str(e)};traceback.print_exc()
json.dump(result,open('/profile/cudnn_bench.json','w'),indent=2)
