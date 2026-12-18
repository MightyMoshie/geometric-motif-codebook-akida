import os, json, time
os.environ["CNN2SNN_TARGET_AKIDA_VERSION"]="v1"
from pathlib import Path
import numpy as np, tf_keras as keras, akida
LABELS=["yes","no","up","down","left","right","on","off","stop","go","silence","unknown"]
rows=[json.loads(l) for l in open("data-full/manifest-official.jsonl")]
sel=[r for r in rows if r["split"]=="test"]
X,Y=[],[]
for r in sel:
    mel=np.load(os.path.join("data-full/mels",Path(r["path"]).parent.name+"__"+Path(r["path"]).stem+".npy"))
    m=np.zeros((40,98),dtype=np.float32); m[:,:min(98,mel.shape[1])]=mel[:,:98]
    X.append(m); Y.append(LABELS.index(r["label"]))
X=np.array(X,dtype=np.float32)[...,None]; Y=np.array(Y)
Xq=np.round((np.clip(X,-3,3)+3)/6*255).astype(np.uint8)
model=akida.Model("results/keywordcnn_akida_qat.fbz")
dev=akida.devices(); model.map(dev[0])
t0=time.time(); F=model.forward(Xq); dt=time.time()-t0
f=F.astype(np.float32)/15.0
out=np.zeros((len(f),4,8,64),dtype=np.float32)
for i in range(4):
    for j in range(8):
        out[:,i,j]=f[:,i*2:i*2+3,j*3:j*3+3].mean(axis=(1,2))
P=out.reshape(len(f),-1)
for name in ["mlp512-30ep","mlp256-30ep"]:
    head=keras.models.load_model(f"results/akida_host_head_{name}.keras")
    pred=head.predict(P,batch_size=512,verbose=0).argmax(1)
    bal=np.mean([(pred[Y==c]==c).mean() for c in range(12) if (Y==c).any()])
    print(f"SILICON {name}: acc={(pred==Y).mean():.4f} bal={bal:.4f} {len(Xq)/dt:.0f} inf/s",flush=True)
    for c in range(12):
        if (Y==c).any(): print(f"  {LABELS[c]} recall {(pred[Y==c]==c).mean():.3f} n={(Y==c).sum()}")
print("VERIFY DONE")
