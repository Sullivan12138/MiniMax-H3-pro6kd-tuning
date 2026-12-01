# Event timings measure elapsed stream intervals, not exclusive GPU kernel time.
import functools, json, os, time
_P_EVENTS=[]
_P_LAYER="outside"
_P_ACTIVE=False
_P_STEP=0
def _p_wrap(fn, label):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global _P_LAYER
        if not _P_ACTIVE: return fn(*args, **kwargs)
        old=_P_LAYER
        if label.startswith("layer:"): _P_LAYER=label.split(":",1)[1]
        name=_P_LAYER+"/"+label
        a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
        a.record()
        try: return fn(*args, **kwargs)
        finally:
            b.record(); _P_EVENTS.append((name,a,b)); _P_LAYER=old
    return wrapped
_p_original_forward=MiniMaxH3DiTModel.forward
def _p_model_forward(self,*args,**kwargs):
    global _P_ACTIVE,_P_STEP
    if not getattr(self,"_p_installed",False):
        for name,mod in self.named_modules():
            if isinstance(mod,MiniMaxH3DiTBlock):
                mod.forward=_p_wrap(mod.forward,"layer:"+name)
            elif isinstance(mod,MiniMaxH3Attention):
                mod.forward=_p_wrap(mod.forward,"attention_total:"+name)
            elif isinstance(mod,MiniMaxH3MLP):
                mod.forward=_p_wrap(mod.forward,"mlp_total:"+name)
            elif name.endswith((".fc1",".fc2",".qkv_proj",".out_proj",".proj")):
                mod.forward=_p_wrap(mod.forward,"gemm_module:"+name)
        self._p_installed=True
    _P_ACTIVE=os.path.exists("/profile/ENABLE")
    if not _P_ACTIVE: return _p_original_forward(self,*args,**kwargs)
    torch.cuda.synchronize()
    start=time.perf_counter()
    try: return _p_original_forward(self,*args,**kwargs)
    finally:
        torch.cuda.synchronize()
        data={"step":_P_STEP,"rank":torch.distributed.get_rank(),"wall_ms":(time.perf_counter()-start)*1000,
              "events":[{"name":n,"ms":a.elapsed_time(b)} for n,a,b in _P_EVENTS]}
        with open("/profile/rank%d.jsonl"%data["rank"],"a") as f: f.write(json.dumps(data)+"\n")
        _P_EVENTS.clear();_P_STEP+=1;_P_ACTIVE=False
MiniMaxH3DiTModel.forward=_p_model_forward
for _p_name in ("_minimax_h3_attention_core_impl","_usp_input_all_to_all_packed_qkv","_usp_output_all_to_all"):
    if _p_name in globals(): globals()[_p_name]=_p_wrap(globals()[_p_name],_p_name)
_p_bind=_minimax_h3_bind_attention_backend
def _p_bind_profile(attention,dtype):
    _p_bind(attention,dtype)
    impl=attention._attention_impl
    if impl is not None and not getattr(impl,"_p_installed",False):
        impl.forward_varlen=_p_wrap(impl.forward_varlen,"attention_kernel_path")
        impl._p_installed=True
_minimax_h3_bind_attention_backend=_p_bind_profile
# Capture distributed entry points; async operations are launch intervals only.
for _p_name in ("all_to_all_single","all_to_all","all_reduce","all_gather_into_tensor","all_gather"):
    if hasattr(torch.distributed,_p_name):
        setattr(torch.distributed,_p_name,_p_wrap(getattr(torch.distributed,_p_name),"comm:"+_p_name))
