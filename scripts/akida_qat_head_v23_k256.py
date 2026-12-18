"""V23 K=256 constrained QAT. Based on V19 intermediate code LR (1e-4=0.5x) + KD90 uw2.5/3/3.5, plus seed variance low25+KD90 uw2.5 seeds1-3. Based on V18: freeze teacher codes / lower code LR, uw2/2.5/3, gentle-or-no KD, T70 EMA val sel ep25-45. Based on V17 (teacher 90.36/89.86). code_lr=0 => codes excluded from optimizer (frozen); code eta_min proportional (5% of base, matches 2e-4->1e-5)."""
import json,time,copy,sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from snn_model import codebook_metrics
dev="cuda"; LABELS=["yes","no","up","down","left","right","on","off","stop","go","silence","unknown"]
K,ZB,HB,SEG=256,0.5,3.0,8; EPOCHS,B=50,128
rows=[json.loads(l) for l in open("data-full/manifest-official.jsonl")]
y={s:np.array([LABELS.index(r["label"]) for r in rows if r["split"]==s]) for s in ["train","val","test"]}
Fm={}
for s in y:
    a=np.load(f"results/akida_sim_feats_{s}.npy")
    Fm[s]=torch.from_numpy(np.ascontiguousarray(a.transpose(0,2,1,3)).reshape(len(a),25,640)).to(dev)
    print("cached",s,tuple(Fm[s].shape),flush=True)
def batch(s,idx):
    return Fm[s][torch.as_tensor(np.asarray(idx),device=dev)].float()/15.0

# --- teacher ---
import snntorch as snn
from snn_model import VectorQuantizer
class Teacher(nn.Module):
    def __init__(self):
        super().__init__(); self.encode=nn.Linear(640,256)
        self.lif=snn.Leaky(beta=0.9,threshold=1.0,spike_grad=snn.surrogate.fast_sigmoid(slope=25))
        self.to_code=nn.Linear(256,64); self.vq=VectorQuantizer(128,64); self.readout=nn.Linear(384,12); self.vq_on=True
    def forward(self,x):
        h=self.encode(x); mem=self.lif.init_leaky(); outs=[]
        for t in range(h.shape[1]):
            spk,mem=self.lif(h[:,t,:],mem); outs.append(spk)
        z=self.to_code(torch.stack(outs,1)); z_q,_,idx=self.vq(z)
        codes=self.vq.normalized_codes(); zn=F.normalize(z,dim=-1)
        dist=((zn.unsqueeze(2)-codes)**2).sum(-1); soft=torch.softmax(-dist/0.1,dim=-1).mean(1)
        hard=F.one_hot(idx.view(z.shape[0],z.shape[1]),128).float().mean(1); hist=hard+soft-soft.detach()
        seg=F.adaptive_avg_pool1d(z_q.transpose(1,2),4).reshape(z.shape[0],-1)
        return self.readout(torch.cat([seg,hist],1))
TLOG={}
with torch.no_grad():
    tm=Teacher().to(dev); tsd=torch.load("results/akida_vq_head60.pt",map_location=dev); tm.load_state_dict(tsd.get("model",tsd)); tm.eval(); tm.vq_on=True
    codes_before=tm.vq.codes.clone()
    for sp in ["train","val","test"]:
        outs=[]
        for i in range(0,len(y[sp]),256): outs.append(tm(batch(sp,np.arange(i,min(i+256,len(y[sp]))))).cpu())
        TLOG[sp]=torch.cat(outs); pred=TLOG[sp].argmax(1).numpy(); yy=y[sp]
        rec=[float((pred[yy==c]==c).mean()) if (yy==c).any() else float('nan') for c in range(12)]
        print(f"TEACHER {sp} acc={(pred==yy).mean():.4f} bal={np.nanmean(rec):.4f} unk={rec[11]:.4f}",flush=True)
    assert torch.equal(codes_before,tm.vq.codes), "teacher codes mutated!"
    del tm
def ste(x,xq): return x+(xq-x).detach()
def fq_weight(w,bits=4):
    qmax=7; scale=(w.detach().abs().amax(dim=1,keepdim=True)/qmax).clamp(min=1e-12)
    return ste(w,torch.round(w.detach()/scale).clamp(-8,7)*scale)
def fq_br(x,bound):
    step=bound/15; return ste(x,torch.round(x.detach().clamp(0,bound)/step)*step)
class QATHead(nn.Module):
    def __init__(self):
        super().__init__(); self.encode=nn.Linear(640,256); self.to_code=nn.Linear(256,64)
        self.codes=nn.Parameter(F.normalize(torch.randn(K,64),dim=1)); self.readout=nn.Linear(256+K,12)
        self.soft_on=False; self.tau=0.85; self.ss=6.0
    def encode_seg(self,x):
        xs=F.adaptive_avg_pool1d(x.transpose(1,2),SEG).transpose(1,2)
        h=fq_br(F.relu(F.linear(xs,fq_weight(self.encode.weight),self.encode.bias)),HB)
        zraw=F.linear(h,fq_weight(self.to_code.weight),self.to_code.bias)
        return fq_br(F.relu(zraw),ZB)-fq_br(F.relu(-zraw),ZB)
    def forward(self,x):
        z=self.encode_seg(x); cq=fq_weight(self.codes); cqn=F.normalize(cq,dim=1)
        s=2*torch.einsum('btd,kd->btk',z,cq)-(cq**2).sum(1)
        if self.soft_on:
            a=fq_br(F.relu(s-self.tau)*self.ss,1.0); hist=a.mean(1)
            mass=a.sum(-1,keepdim=True).clamp(min=1e-6); z_q=torch.einsum('btk,kd->btd',a/mass,cqn)
        else:
            a=torch.zeros(z.shape[0],z.shape[1],K,device=z.device); hist=torch.zeros(z.shape[0],K,device=z.device); z_q=z
        seg=F.adaptive_avg_pool1d(z_q.transpose(1,2),4).reshape(z.shape[0],-1)
        return F.linear(torch.cat([seg,hist],1),fq_weight(self.readout.weight),self.readout.bias),s,z,a
def dkl_fn(codes):
    d=np.linalg.norm(codes[:,None]-codes[None],axis=-1); np.fill_diagonal(d,np.inf)
    knn=np.sort(d,axis=1)[:,:4].ravel(); hist,edges=np.histogram(knn,bins=20,density=True)
    c=(edges[:-1]+edges[1:])/2; klein=c**-2; klein/=np.trapezoid(klein,c); eps=1e-9
    return float(np.sum(hist*np.log((hist+eps)/(klein+eps)))*(edges[1]-edges[0]))
INIT_CODES=None
@torch.no_grad()
def evaluate(model,tag,split="val",full=True):
    model.eval(); preds=[]; idxs=[]; soft=torch.zeros(K); yy=y[split]
    for i in range(0,len(yy),256):
        logits,s,z,a=model(batch(split,np.arange(i,min(i+256,len(yy)))))
        preds.append(logits.argmax(1).cpu().numpy()); idxs.append(s.argmax(-1).cpu().numpy().ravel()); soft+=a.reshape(-1,K).sum(0).cpu()
    pred=np.concatenate(preds); acc=float((pred==yy).mean())
    rec=[float((pred[yy==c]==c).mean()) if (yy==c).any() else float('nan') for c in range(12)]
    bal=float(np.nanmean(rec)); m=codebook_metrics(np.concatenate(idxs),K); p=soft/soft.sum()
    sperp=float(torch.exp(-(p[p>0]*torch.log(p[p>0])).sum())) if soft.sum()>0 else float('nan')
    dkl=dkl_fn(F.normalize(fq_weight(model.codes.detach()),dim=1).cpu().numpy()) if full else float('nan')
    drift=float((F.normalize(model.codes.detach(),dim=1)-INIT_CODES).norm(dim=1).mean()) if INIT_CODES is not None else float('nan')
    print(f"{tag} acc={acc:.4f} bal={bal:.4f} unk={rec[11]:.4f} hard_used={m['used_fraction']:.3f} hard_perp={m['perplexity']:.1f} soft_used={(soft>0).float().mean():.3f} soft_perp={sperp:.1f} DKL={dkl:.3f} code_drift={drift:.4f}",flush=True)
    return dict(acc=acc,bal=bal,rec=rec,hard_used=float(m['used_fraction']),hard_perp=float(m['perplexity']),soft_used=float((soft>0).float().mean()),soft_perp=sperp,dkl=dkl,code_drift=drift)
def run(name,mode,unk_w,tmax,alpha=0.5,kt=3.0,code_lr=2e-4,seed=0):
    global INIT_CODES
    print(f"\n=== {name} mode={mode} unk_w={unk_w} T_max={tmax} alphaCE={alpha} KT={kt} code_lr={code_lr} seed={seed} epochs={EPOCHS} ===",flush=True); torch.manual_seed(seed); np.random.seed(seed)
    model=QATHead().to(dev); sd=torch.load("results/akida_vq_head60.pt",map_location=dev); sd=sd.get("model",sd)
    with torch.no_grad():
        model.encode.weight.copy_(sd["encode.weight"]); model.encode.bias.copy_(sd["encode.bias"])
        model.to_code.weight.copy_(sd["to_code.weight"]); model.to_code.bias.copy_(sd["to_code.bias"])
        tcodes=F.normalize(sd["vq.codes"],dim=1)  # 128x64 teacher
        g=torch.Generator(device="cpu").manual_seed(1234+seed)
        if mode.startswith("dup"):
            sigma=float(mode[3:])/100.0
            noise=torch.randn(128,64,generator=g).to(dev)*sigma
            codes256=F.normalize(torch.cat([tcodes+noise,tcodes-noise],0),dim=1)
            # hist readout: duplicate teacher hist weights, halved (each duplicate hist entry ~= original)
            hist_w=torch.cat([sd["readout.weight"][:,256:]/2,sd["readout.weight"][:,256:]/2],1)
        elif mode=="kmeans":
            # k-means (Lloyd, cosine-ish on normalized z) on teacher-encoder segment z from train subset
            with torch.no_grad():
                zs=[]
                for i in range(0,20000,256):
                    xb=batch("train",np.arange(i,min(i+256,20000)))
                    xs=F.adaptive_avg_pool1d(xb.transpose(1,2),SEG).transpose(1,2)
                    h=F.relu(F.linear(xs,model.encode.weight,model.encode.bias))
                    zraw=F.linear(h,model.to_code.weight,model.to_code.bias)
                    z=F.relu(zraw).clamp(max=ZB)-F.relu(-zraw).clamp(max=ZB)
                    zs.append(F.normalize(z.reshape(-1,64),dim=1))
                Z=torch.cat(zs); print(" kmeans Z",tuple(Z.shape),flush=True)
                perm=torch.randperm(len(Z),generator=torch.Generator(device="cpu").manual_seed(7))[:K].to(dev)
                cent=Z[perm].clone()
                for it in range(50):
                    lab=(Z@cent.T).argmax(1)
                    newc=torch.zeros_like(cent); newc.index_add_(0,lab,Z)
                    cnt=torch.bincount(lab,minlength=K).clamp(min=1).unsqueeze(1).float()
                    newc=F.normalize(newc/cnt,dim=1)
                    empty=(torch.bincount(lab,minlength=K)==0)
                    if empty.any(): newc[empty]=Z[torch.randint(0,len(Z),(int(empty.sum()),),device=dev)]
                    if (newc-cent).abs().max()<1e-5: cent=newc; break
                    cent=newc
                print(f" kmeans done it={it} used={float((torch.bincount(lab,minlength=K)>0).float().mean()):.3f}",flush=True)
            codes256=cent
            # hist readout from nearest teacher code, scaled by teacher-code assignment count
            nearest=(codes256@tcodes.T).argmax(1)
            assign_cnt=torch.bincount(nearest,minlength=128).clamp(min=1).float()
            hist_w=sd["readout.weight"][:,256:][:,nearest]/assign_cnt[nearest]
        else: raise ValueError(mode)
        model.codes.copy_(codes256)
        model.readout.weight.copy_(torch.cat([sd["readout.weight"][:,:256],hist_w],1)); model.readout.bias.copy_(sd["readout.bias"])
    INIT_CODES=F.normalize(model.codes.detach().clone(),dim=1)
    if code_lr==0: model.codes.requires_grad_(False)
    ema=copy.deepcopy(model); [p.requires_grad_(False) for p in ema.parameters()]
    counts=np.bincount(y["train"],minlength=12).astype(np.float64)
    cw=np.minimum(len(y["train"])/(12*np.maximum(counts,1)),50.0); cw[11]*=unk_w
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(cw,dtype=torch.float32,device=dev))
    groups=[{"params":[model.encode.weight,model.encode.bias,model.to_code.weight,model.to_code.bias],"lr":5e-4,"weight_decay":0,"eta_min":1e-5}]
    if code_lr>0: groups.append({"params":[model.codes],"lr":code_lr,"weight_decay":0,"eta_min":code_lr*0.05})
    groups.append({"params":[model.readout.weight,model.readout.bias],"lr":1e-3,"weight_decay":0,"eta_min":1e-5})
    opt=torch.optim.AdamW(groups)
    base_lrs=[g["lr"] for g in opt.param_groups]; eta_mins=[g["eta_min"] for g in opt.param_groups]
    def sched_step(t):
        import math
        f=(1+math.cos(math.pi*min(t,tmax)/tmax))/2
        for g,b,e in zip(opt.param_groups,base_lrs,eta_mins): g["lr"]=e+(b-e)*f
    best={"score":-1}; hist=[]
    for ep in range(EPOCHS):
        if ep==3:
            model.soft_on=True; ema.load_state_dict(model.state_dict()); ema.soft_on=True
            print(f" soft ON K256 mode={mode} codes kept",flush=True)
        if mode=="temp" and ep>=3:
            t=min(1.0,(ep-3)/32); model.ss=6.0+14.0*t; model.tau=0.85-0.25*t  # sharpen 6->20, tau .85->.60
            ema.ss,ema.tau=model.ss,model.tau
        aux_now=1.0
        print(f" ep{ep+1} aux_scale={aux_now}",flush=True)
        t0=time.time(); model.train(); perm=np.random.RandomState(seed*1000+ep).permutation(len(y["train"])); tot=corr=seen=0
        for i in range(0,len(y["train"]),B):
            idx=perm[i:i+B]; xb=batch("train",idx); yb=torch.from_numpy(y["train"][idx]).to(dev)
            opt.zero_grad(); logits,s,z,a=model(xb); ce=loss_fn(logits,yb)
            if alpha<1.0:
                tl=TLOG["train"][torch.as_tensor(idx)].to(dev)
                kd=F.kl_div(F.log_softmax(logits/kt,1),F.softmax(tl/kt,1),reduction="batchmean")*kt*kt
                loss=alpha*ce+(1-alpha)*kd
            else:
                loss=ce
            if model.soft_on:
                cq=fq_weight(model.codes); cqn=F.normalize(cq,dim=1); zn=F.normalize(z,dim=-1)
                commit=((zn-cqn[s.argmax(-1)].detach())**2).mean(); norm_reg=((z.norm(dim=-1)-1)**2).mean()
                etemp=0.05-0.03*min(1.0,max(0,(ep-3)/32)) if mode=="temp" else 0.05
                sa=torch.softmax(torch.einsum('btd,kd->btk',zn,cqn)/etemp,dim=-1).mean(dim=(0,1))
                entropy=-(sa*(sa+1e-9).log()).sum(); aux_scale=1.0
                loss=loss+aux_scale*(0.1*commit+0.05*norm_reg-0.01*entropy)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            if ep>=3:
                with torch.no_grad():
                    for pe,pm in zip(ema.parameters(),model.parameters()): pe.mul_(0.999).add_(pm.detach(),alpha=0.001)
            tot+=loss.item()*len(idx); corr+=(logits.argmax(1)==yb).sum().item(); seen+=len(idx)
        sched_step(ep+1)
        cand=[("raw",model)]+([("ema",ema)] if ep>=3 else []) if (ep==0 or ep>=19) else []
        for cname,cm in cand:
            r=evaluate(cm,f"{name} ep{ep+1} {cname} VAL loss={tot/seen:.4f} train={corr/seen:.4f} {time.time()-t0:.0f}s",full=False)
            hist.append(dict(epoch=ep+1,cand=cname,**r)); score=(r["acc"]+r["bal"])/2
            if 25<=ep+1<=45 and score>best["score"]:
                best=dict(score=score,epoch=ep+1,cand=cname,val=r)
                torch.save({"model":cm.state_dict(),"soft_on":True,"epoch":ep+1,"cand":cname,"tau":cm.tau,"ss":cm.ss},f"results/akida_qat_{name}_bestval.pt")
                print(f"  NEW BEST {name} ep{ep+1} {cname} score={score:.4f}",flush=True)
    torch.save({"model":model.state_dict(),"soft_on":True,"epoch":EPOCHS,"tau":model.tau,"ss":model.ss},f"results/akida_qat_{name}_final.pt")
    fin=evaluate(model,f"{name} FINAL TEST","test")
    ck=torch.load(f"results/akida_qat_{name}_bestval.pt",map_location=dev)
    model.load_state_dict(ck["model"]); model.soft_on=True; model.tau,model.ss=ck.get("tau",0.85),ck.get("ss",6.0)
    bv=evaluate(model,f"{name} BESTVAL ep{ck['epoch']} {ck['cand']} VAL")
    bt=evaluate(model,f"{name} BESTVAL ep{ck['epoch']} {ck['cand']} TEST","test")
    bt2=evaluate(model,f"{name} BESTVAL TEST repeat","test"); assert bt["acc"]==bt2["acc"] and bt["bal"]==bt2["bal"]
    for nm,w in [("encode",model.encode.weight),("to_code",model.to_code.weight),("codes",model.codes),("readout",model.readout.weight)]:
        wq=fq_weight(w.detach()); lv=max(len(torch.unique(wq[r])) for r in range(wq.shape[0])); print(f" quant {nm} levels={lv}"); assert lv<=16
    def gate(r): return dict(definitive=bool(r["acc"]>=0.8836 and r["bal"]>=0.8786),within1=bool(r["acc"]>=0.8936 and r["bal"]>=0.8886),soft_health=bool(r["soft_used"]>=0.95 and r["soft_perp"]>=180),hard_health=bool(r["hard_used"]>=0.95 and r["hard_perp"]>=180))
    if code_lr==0: assert float((F.normalize(model.codes.detach(),dim=1)-INIT_CODES).abs().max())<1e-5, "frozen codes moved!"
    print(f"{name} GATE bestval {gate(bt)} final {gate(fin)}",flush=True)
    out=dict(name=name,mode=mode,unk_w=unk_w,tmax=tmax,alpha=alpha,kt=kt,code_lr=code_lr,seed=seed,epochs=EPOCHS,best_epoch=int(ck["epoch"]),best_cand=ck["cand"],best_val=bv,best_test=bt,final_test=fin,gate_best=gate(bt),history=hist)
    json.dump(out,open(f"results/akida_qat_{name}_summary.json","w"),indent=1,default=float); return out
if __name__=="__main__":
    # (name, mode, uw, tmax, alphaCE, KT, code_lr, seed)  mid50=1e-4, KD90, uw3, T70
    configs=[
        ("v23_k256_dup5_kd90_uw3","dup5",3.0,70,0.9,2.0,1e-4,0),
        ("v23_k256_dup10_kd90_uw3","dup10",3.0,70,0.9,2.0,1e-4,0),
        ("v23_k256_kmeans_kd90_uw3","kmeans",3.0,70,0.9,2.0,1e-4,0),
    ]
    sel=sys.argv[1:] or [c[0] for c in configs]; results=[]
    for name,mode,uw,tmax,alpha,kt,clr,seed in configs:
        if name not in sel: continue
        r=run(name,mode,uw,tmax,alpha,kt,clr,seed); results.append(r)
        if r["gate_best"]["definitive"]:
            print(f"PASS seed0 {name} -> multi-seed confirmation seeds1-4",flush=True)
            for sd_ in [1,2,3,4]:
                results.append(run(f"{name}_s{sd_}",mode,uw,tmax,alpha,kt,clr,sd_))
    json.dump([{k:v for k,v in r.items() if k!="history"} for r in results],open("results/akida_qat_v23_summary.json","w"),indent=1,default=float)
    print("\nSUMMARY")
    for r in results: print(r["name"],f"mode={r['mode']} code_lr={r['code_lr']} seed={r['seed']} best ep{r['best_epoch']} {r['best_cand']} val {r['best_val']['acc']:.4f}/{r['best_val']['bal']:.4f} test {r['best_test']['acc']:.4f}/{r['best_test']['bal']:.4f} sum {r['best_test']['acc']+r['best_test']['bal']:.4f} unk {r['best_test']['rec'][11]:.4f} soft {r['best_test']['soft_used']:.3f}/{r['best_test']['soft_perp']:.1f} hard {r['best_test']['hard_used']:.3f}/{r['best_test']['hard_perp']:.1f} drift {r['best_test']['code_drift']:.4f} gate {r['gate_best']}")
