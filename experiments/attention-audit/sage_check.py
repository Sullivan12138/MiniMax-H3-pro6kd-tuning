exec(open('/profile/bench_sage_v1.py').read().split('res=')[0])
ref=call('flash');out=call('sage')
for start,stop in [(0,37730),(37730,37760)]:
 r=ref[start:stop].float();o=out[start:stop].float();d=o-r
 print(start,stop,'rel_l2',(d.norm()/r.norm()).item(),'rmse',d.square().mean().sqrt().item(),'max',d.abs().max().item(),'cos',torch.nn.functional.cosine_similarity(r.flatten(),o.flatten(),dim=0).item())
