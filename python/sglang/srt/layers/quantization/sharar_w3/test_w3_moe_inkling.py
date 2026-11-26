import json, sys, time, torch
from safetensors import safe_open
from sglang.srt.layers.quantization.sharar_w3 import w3, w3_moe, inkling_w3 as ik
INK=sys.argv[1]; L=int(sys.argv[2]) if len(sys.argv)>2 else 7
E2M1=torch.tensor((0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0))
def deq(f, name):
    w=f.get_tensor(name+"_weight"); s=f.get_tensor(name+"_scale")
    if w.dtype==torch.uint8:
        amax=f.get_tensor(name+"_weight_amax") if False else None
    return w,s
idx=json.load(open(f"{INK}/model.safetensors.index.json"))["weight_map"]
pre=f"model.llm.layers.{L}.mlp.experts."
f=safe_open(f"{INK}/"+idx[pre+"w13_weight"],"pt",device="cpu")
def dequant(name):
    w=f.get_tensor(pre+name+"_weight"); s=f.get_tensor(pre+name+"_weight_scale")
    if w.dtype==torch.uint8:
        amax=f.get_tensor(pre+name+"_weight_amax").float(); den=f.get_tensor(pre+name+"_weight_outer_scale_denominator").float()
        b=torch.arange(256); bv=torch.stack((E2M1[b&0xF],E2M1[b>>4]),-1)
        v=bv[w.long()].reshape(*s.shape,16)*s.float()[...,None]
        return (v*(amax/den)[:,None,None,None]).reshape(w.shape[0],w.shape[1],-1)
    v=w.float().reshape(*s.shape,32)*torch.exp2(s.float()-127)[...,None]
    return v.reshape(w.shape[0],w.shape[1],-1)
NE=32; w13=dequant("w13")[:NE].cuda(); w2=dequant("w2")[:NE].cuda()
print("w13",tuple(w13.shape),"w2",tuple(w2.shape))
ex=ik.pack_nearest(w13,w2)
torch.manual_seed(0)
for M in (1,4,16,48,200,1500):
    x=torch.randn(M,ik.HIDDEN,device='cuda').to(torch.bfloat16)
    ids=torch.stack([torch.randperm(NE,device="cuda")[:8] for _ in range(M)]).int()
    wt=torch.rand(M,8,device='cuda'); wt=wt/wt.sum(-1,keepdim=True)*8
    y=w3_moe.w3_moe(ex,x,ids,wt)
    n=min(M,24)
    ref=ik.reference(ex,x[:n],ids[:n],wt[:n]).float()
    fp=ik.bf16_reference(w13,w2,x[:n],ids[:n],wt[:n]).float()
    e1=((y[:n].float()-ref).norm()/ref.norm()).item(); e2=((y[:n].float()-fp).norm()/fp.norm()).item()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(20): w3_moe.w3_moe(ex,x,ids,wt)
    torch.cuda.synchronize()
    print(f"M={M:5d} kernel-vs-ref {e1:.4f}  kernel-vs-nvfp4-bf16 {e2:.4f}  {1e3*(time.time()-t)/20:.3f} ms")
