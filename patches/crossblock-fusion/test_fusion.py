import importlib.util,torch,json,types
from torch import nn
torch.set_grad_enabled(False)
spec=importlib.util.spec_from_file_location("h3_fusion_candidate","/tmp/crossblock-fusion/minimax_h3.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.MINIMAX_H3_NORM_MODULATE=types.SimpleNamespace(is_enabled=lambda block:True)
class Attn(nn.Module):
 def __init__(self):super().__init__();self.qkv_proj=nn.Identity()
 def forward(self,x,**kw):return (x*0.5+0.01).to(torch.bfloat16)
class MLP(nn.Module):
 def __init__(self):super().__init__();self.fc1=nn.Identity()
 def forward(self,x):return (x*0.25).to(torch.bfloat16)
def block(i):
 b=m.MiniMaxH3DiTBlock.__new__(m.MiniMaxH3DiTBlock);nn.Module.__init__(b)
 b.layer_index=i;b.adaln_proj=None;b.preserve_input_for_cache_dit=False
 b.norm1=nn.RMSNorm(5376,eps=1e-6,dtype=torch.bfloat16,device='cuda')
 b.norm2=nn.RMSNorm(5376,eps=1e-6,dtype=torch.bfloat16,device='cuda')
 b.attn=Attn();b.mlp=MLP();return b
results=[]
for rows in [32,4720]:
 for gate_dtype in [torch.bfloat16,torch.float32]:
  torch.manual_seed(1000)
  blocks=[block(i) for i in range(3)]
  x=torch.randn(rows,5376,device='cuda',dtype=torch.bfloat16)
  ids=torch.randint(0,3,(rows,),device='cuda')
  tables=[tuple(torch.randn(3,5376,device='cuda',dtype=(gate_dtype if j in [2,5] else torch.bfloat16))*0.1 for j in range(6)) for _ in blocks]
  common=dict(adaln_input=None,combined_indices=ids,rope_cache=None,cu_seqlens=None,max_seqlen=rows)
  ref=x.clone()
  for b,t in zip(blocks,tables):ref=b(ref,adaln_params=t,**common)
  out=x.clone();pending=None
  for i,(b,t) in enumerate(zip(blocks,tables)):
   out=b(out,adaln_params=t,incoming_residual=pending,defer_mlp_residual=i<2,**common)
   if i<2:out,g,h=out;pending=(g,h)
  err=(out.float()-ref.float()).abs().max().item()
  assert err==0,(rows,gate_dtype,err)
  results.append(dict(rows=rows,hidden=5376,blocks=3,gate_dtype=str(gate_dtype),max_abs_error=err))
print(json.dumps(results,indent=2))
json.dump(results,open('/tmp/crossblock-fusion/test_results.json','w'),indent=2)
# Isolate exact real-shape residual+norm fusion performance.
x=torch.randn(4720,5376,device='cuda',dtype=torch.bfloat16)
other=torch.randn_like(x);g=torch.randn(3,5376,device='cuda',dtype=torch.bfloat16)*.1
shift=torch.randn_like(g)*.1;scale=torch.randn_like(g)*.1
idx=torch.randint(0,3,(4720,),device='cuda');norm=nn.RMSNorm(5376,eps=1e-6,device='cuda',dtype=torch.bfloat16)
def separate():
 m._modulate_gate(x,g,other,idx,dtype=torch.bfloat16)
 return m._modulate_rmsnorm_scale_shift(x,norm,shift,scale,idx,dtype=torch.bfloat16,fused=True)
def fused():
 return m.indexed_gate_rmsnorm_scale_shift_(x,g,other,norm.weight,shift,scale,idx,norm.eps)
import statistics
timings={}
for name,fn in [('separate',separate),('cross_block_fused',fused)]:
 for _ in range(10):fn()
 pairs=[]
 for _ in range(100):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();fn();b.record();pairs.append((a,b))
 torch.cuda.synchronize();v=[a.elapsed_time(b) for a,b in pairs];timings[name]=statistics.median(v)
json.dump(timings,open('/tmp/crossblock-fusion/microbench.json','w'),indent=2);print(timings)
