import os,json,time
from sageattention import sageattn
_S_STEP=0
_S_SAGE=False
_S_COMPARE=False
_S_REQUEST=-1
_S_STATS=[]
_S_MODEL=MiniMaxH3DiTModel.forward
def _s_forward(self,*a,**kw):
 global _S_STEP,_S_SAGE,_S_COMPARE
 _S_SAGE=os.path.exists("/profile/SAGE")
 _S_COMPARE=os.path.exists("/profile/COMPARE")
 if not getattr(self,"_sage_hooked",False):
  self._sage_hooked=True
 _S_STEP+=1
 return _S_MODEL(self,*a,**kw)
MiniMaxH3DiTModel.forward=_s_forward
_s_bind_original=_minimax_h3_bind_attention_backend
def _s_bind(attention,dtype):
 _s_bind_original(attention,dtype)
 impl=attention._attention_impl
 if impl is None or getattr(impl,"_sage_hooked",False):return
 original=impl.forward_varlen
 def forward(q,k,v,**kw):
  if not _S_SAGE:return original(q,k,v,**kw)
  bounds=kw.get("cu_seqlens_host")
  if bounds is None:bounds=kw["cu_seqlens"].tolist()
  out=torch.empty_like(q)
  # Preserve original BF16 behavior on tiny padding segments: v1 has large short-segment error.
  for start,stop in zip(bounds[:-1],bounds[1:]):
   if start==stop:continue
   if stop-start<128:
    z=impl.forward(q[start:stop].unsqueeze(0),k[start:stop].unsqueeze(0),v[start:stop].unsqueeze(0),None)[0]
   else:
    z=sageattn(q[start:stop].unsqueeze(0),k[start:stop].unsqueeze(0).clone(),v[start:stop].unsqueeze(0),tensor_layout="NHD",is_causal=False,sm_scale=impl.softmax_scale,smooth_k=True)[0]
   out[start:stop].copy_(z)
  rank=torch.distributed.get_rank()
  step=(_S_STEP-1)%50
  if _S_COMPARE and rank==0 and step in (0,25,49) and attention.prefix in ("blocks.0.attn","blocks.25.attn","blocks.49.attn"):
   ref=original(q,k,v,**kw)
   n=bounds[1];r=ref[:n].float();o=out[:n].float();d=o-r
   row=dict(step=step,layer=attention.prefix,shape=list(q.shape),stride=list(q.stride()),relative_l2=(d.norm()/r.norm()).item(),rmse=d.square().mean().sqrt().item(),max_abs_error=d.abs().max().item(),cosine=torch.nn.functional.cosine_similarity(r.flatten(),o.flatten(),dim=0).item())
   with open("/profile/real_qkv_errors.jsonl","a") as f:f.write(json.dumps(row)+"\n")
   if step==0 and attention.prefix=="blocks.0.attn":
    torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),bounds=bounds,scale=impl.softmax_scale),"/profile/real_qkv.pt")
  return out
 impl.forward_varlen=forward;impl._sage_hooked=True
_minimax_h3_bind_attention_backend=_s_bind
