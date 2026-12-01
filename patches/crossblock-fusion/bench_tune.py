import torch,triton,json,statistics
from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import _indexed_gate_rmsnorm_scale_shift_kernel as kernel
from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import rmsnorm_indexed_scale_shift
from sglang.kernels.ops.diffusion import indexed_gate_bf16_
torch.set_grad_enabled(False);torch.manual_seed(1000)
rows,dim=4720,5376
x=torch.randn(rows,dim,device='cuda',dtype=torch.bfloat16)
other=torch.randn_like(x);gate=torch.randn(3,dim,device='cuda',dtype=torch.bfloat16)*.1
shift=torch.randn_like(gate)*.1;scale=torch.randn_like(gate)*.1;w=torch.ones(dim,device='cuda',dtype=torch.bfloat16)
idx=torch.randint(0,3,(rows,),device='cuda');out=torch.empty_like(x)
def separated():
 indexed_gate_bf16_(x,gate,other,idx)
 return rmsnorm_indexed_scale_shift(x,w,shift,scale,idx,1e-6)
def fused(warps):
 kernel[(rows,)](out,x,other,gate,w,scale,shift,idx,gate.stride(0),scale.stride(0),idx.stride(0),DIM=dim,EPS=1e-6,BLOCK_SIZE_DIM=triton.next_power_of_2(dim),num_warps=warps)
 return out
timings={}
for label,fn in [('separated',separated)]+[(f'fused_warps_{n}',lambda n=n:fused(n)) for n in [4,8,16]]:
 for _ in range(10):fn()
 batches=[]
 for _ in range(3):
  pairs=[]
  for _ in range(100):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();fn();b.record();pairs.append((a,b))
  torch.cuda.synchronize();batches.append(statistics.median([a.elapsed_time(b) for a,b in pairs]))
 timings[label]=batches
print(json.dumps(timings,indent=2));json.dump(timings,open('/tmp/crossblock-fusion/tune_results.json','w'),indent=2)
