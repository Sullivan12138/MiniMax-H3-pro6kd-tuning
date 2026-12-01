import os,json,functools
from torch.utils._python_dispatch import TorchDispatchMode
_A_ACTIVE=False
_A_LAYER="outside"
_A_ROWS=[]
_A_DONE=False
def _a_tensor(x):
 if isinstance(x,torch.Tensor):
  return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device),contiguous=x.is_contiguous(),storage_offset=x.storage_offset())
 if isinstance(x,(tuple,list)):return [_a_tensor(t) for t in x]
 return str(x)
class _AuditOps(TorchDispatchMode):
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  out=func(*args,**(kwargs or {}))
  name=str(func)
  if _A_ACTIVE and any(t in name for t in ('transpose','permute','contiguous','clone','_to_copy','copy_','convert_element_type')):
   _A_ROWS.append(dict(type="operation",layer=_A_LAYER,op=name,inputs=_a_tensor(args),outputs=_a_tensor(out)))
  return out
def _a_scope(fn,label):
 @functools.wraps(fn)
 def wrapped(*a,**kw):
  global _A_LAYER
  if not _A_ACTIVE:return fn(*a,**kw)
  old=_A_LAYER;_A_LAYER=label
  try:
   with torch.profiler.record_function(label):return fn(*a,**kw)
  finally:_A_LAYER=old
 return wrapped
_a_input=_usp_input_all_to_all_packed_qkv
def _a_exchange(q,k,v,*a,**kw):
 if _A_ACTIVE:_A_ROWS.append(dict(type="pre_exchange",layer=_A_LAYER,q=_a_tensor(q),k=_a_tensor(k),v=_a_tensor(v)))
 out=_a_input(q,k,v,*a,**kw)
 if _A_ACTIVE:_A_ROWS.append(dict(type="post_exchange",layer=_A_LAYER,q=_a_tensor(out[0]),k=_a_tensor(out[1]),v=_a_tensor(out[2])))
 return out
_usp_input_all_to_all_packed_qkv=_a_exchange
_a_bind_original=_minimax_h3_bind_attention_backend
def _a_bind(attention,dtype):
 _a_bind_original(attention,dtype)
 impl=attention._attention_impl
 if impl is not None and not getattr(impl,"_audit",False):
  original=impl.forward_varlen
  def forward(q,k,v,*a,**kw):
   if not _A_ACTIVE:return original(q,k,v,*a,**kw)
   _A_ROWS.append(dict(type="backend_input",layer=_A_LAYER,backend=str(attention._attention_backend_enum),impl=type(impl).__module__+"."+type(impl).__name__,q=_a_tensor(q),k=_a_tensor(k),v=_a_tensor(v),max_seqlen=kw.get("max_seqlen"),cu_seqlens_host=kw.get("cu_seqlens_host"),head_dim=q.shape[-1],local_heads=q.shape[-2]))
   with torch.profiler.record_function(_A_LAYER+"/backend"):
    return original(q,k,v,*a,**kw)
  impl.forward_varlen=forward;impl._audit=True
_minimax_h3_bind_attention_backend=_a_bind
_a_model=MiniMaxH3DiTModel.forward
def _a_forward(self,*a,**kw):
 global _A_ACTIVE,_A_DONE
 if not getattr(self,"_audit",False):
  for name,mod in self.named_modules():
   if isinstance(mod,MiniMaxH3Attention):mod.forward=_a_scope(mod.forward,name)
  self._audit=True
 if _A_DONE or not os.path.exists("/profile/ENABLE"):return _a_model(self,*a,**kw)
 rank=torch.distributed.get_rank();_A_ACTIVE=True
 torch.cuda.synchronize()
 try:
  if rank==0:
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
    with _AuditOps():out=_a_model(self,*a,**kw)
   prof.export_chrome_trace("/profile/trace-rank0.json")
   with open("/profile/kernels.txt","w") as f:f.write(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=100))
  else:
   with _AuditOps():out=_a_model(self,*a,**kw)
  torch.cuda.synchronize()
  with open("/profile/audit-rank%d.json"%rank,"w") as f:json.dump(_A_ROWS,f)
  return out
 finally:_A_ACTIVE=False;_A_DONE=True
MiniMaxH3DiTModel.forward=_a_forward
