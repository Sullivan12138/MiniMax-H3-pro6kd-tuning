import ast,os,json,types
import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel,SDPBackend
from sglang.multimodal_gen.runtime.layers import usp as u
torch.set_grad_enabled(False)
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
dist.init_process_group('nccl')
u.get_sp_group=lambda:types.SimpleNamespace(ulysses_group=dist.group.WORLD)
u.get_ulysses_parallel_world_size=lambda:dist.get_world_size()
tree=ast.parse(open(os.path.join(os.path.dirname(__file__),'usp.py')).read())
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['ulysses_head_group_pipelined_attention','_ulysses_uneven_head_group_attention']]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'usp_candidate','exec'),u.__dict__)
def reference(q,k,v,attend):
 rows,heads,dim=q.shape;ws=dist.get_world_size();h=heads//ws
 send=u.pack_qkv_destination_major(q,k,v,ws)
 recv=torch.empty_like(send);dist.all_to_all_single(recv,send)
 group=recv.view(ws*rows,h,3*dim)
 part=attend(*group.split(dim,dim=-1)).contiguous()
 out=torch.empty_like(part);dist.all_to_all_single(out,part)
 return out.view(ws,rows,h,dim).permute(1,0,2,3).reshape(rows,heads,dim)
results=[]
for rows,kind in [(32,'transport'),(32,'attention'),(4720,'attention')]:
 torch.manual_seed(1234+rank)
 base=torch.randn(rows,56,3,128,device='cuda',dtype=torch.bfloat16)
 q,k,v=[base[:,:,i,:] for i in range(3)]
 def attend(q,k,v):
  if kind=='transport':return q+2*k+3*v
  cuts=[0,q.shape[0]] if rows==32 else [0,37730,37760]
  parts=[]
  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
   for a,b in zip(cuts[:-1],cuts[1:]):
    qs,ks,vs=[t[a:b].transpose(0,1).unsqueeze(0) for t in [q,k,v]]
    parts.append(torch.nn.functional.scaled_dot_product_attention(qs,ks,vs,is_causal=False).squeeze(0).transpose(0,1))
  return torch.cat(parts,0)
 expected=reference(q,k,v,attend).clone()
 for repeat in range(3):
  actual=u.ulysses_head_group_pipelined_attention(q,k,v,attend,3,group_sizes=(2,2,3))
  torch.cuda.synchronize()
  err=(actual.float()-expected.float()).abs().max()
  dist.all_reduce(err,op=dist.ReduceOp.MAX)
  assert err.item()==0,(rows,kind,err.item())
 results.append(dict(rows=rows,global_heads=56,head_dim=128,groups=[2,2,3],kind=kind,repeats=3,max_abs_error=err.item()))
try:
 u.ulysses_head_group_pipelined_attention(q,k,v,attend,3,group_sizes=(2,2,2))
 raise AssertionError("invalid groups accepted")
except ValueError:pass
if rank==0:
 print(json.dumps(results,indent=2),flush=True)
 json.dump(results,open(os.path.join(os.path.dirname(__file__),'test_results.json'),'w'),indent=2)
dist.destroy_process_group()
