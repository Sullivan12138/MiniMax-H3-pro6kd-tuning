import torch,json,statistics,time,traceback
from torch.nn.attention import sdpa_kernel,SDPBackend
from sageattention import sageattn_qk_int8_pv_fp8_cuda
torch.set_grad_enabled(False);torch.manual_seed(1000)
saved=torch.load('/quality-fp8/real_qkv.pt',map_location='cpu',weights_only=False)
base=torch.empty((37760,7,3,128),device='cuda',dtype=torch.bfloat16)
for i,n in enumerate(['q','k','v']):base[:,:,i,:].copy_(saved[n])
q,k,v=base[:,:,0,:],base[:,:,1,:],base[:,:,2,:]
def call(kind):
 out=[]
 for start,stop in [(0,37730),(37730,37760)]:
  qs,ks,vs=[x[start:stop].unsqueeze(0) for x in (q,k,v)]
  if kind=='flash':
   with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    z=torch.nn.functional.scaled_dot_product_attention(qs.transpose(1,2),ks.transpose(1,2),vs.transpose(1,2),is_causal=False,dropout_p=0.0,scale=128**-0.5).transpose(1,2)
  else:
   # v1 smooth_k modifies K in place: clone for repeatable inputs; count its cost.
   z=sageattn_qk_int8_pv_fp8_cuda(qs,ks.clone(),vs,tensor_layout='NHD',is_causal=False,sm_scale=128**-0.5,smooth_k=True,qk_quant_gran='per_warp',pv_accum_dtype='fp32+fp16')
  out.append(z.squeeze(0))
 return torch.cat(out,0)
res={'precision':'SageAttention 2.2.0 QK INT8 + PV FP8; BF16 inputs/outputs','input':'real H3 step0 layer0 activations','shape':list(q.shape),'stride':list(q.stride()),'warmup':10,'iterations':30,'includes':'quantization, smoothing, K clone (in-place safety), V cast, segment concatenation','results':{}}
ref=call('flash');torch.cuda.synchronize()
for name in ['flash','sage']:
 try:
  for i in range(10):out=call(name)
  torch.cuda.synchronize();pairs=[]
  for i in range(30):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
   a.record();out=call(name);b.record();pairs.append((a,b))
  torch.cuda.synchronize();ms=[a.elapsed_time(b) for a,b in pairs];d=out.float()-ref.float()
  res['results'][name]={'median_ms':statistics.median(ms),'mean_ms':statistics.mean(ms),'min_ms':min(ms),'max_ms':max(ms),'max_abs_error':d.abs().max().item(),'rmse':d.square().mean().sqrt().item(),'relative_l2':(d.norm()/ref.float().norm()).item()}
  print(name,res['results'][name],flush=True)
 except Exception as e:res['results'][name]={'error':str(e)};traceback.print_exc()
json.dump(res,open('/quality-fp8/real_bench.json','w'),indent=2)
