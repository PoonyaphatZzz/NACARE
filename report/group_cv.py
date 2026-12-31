"""5-fold CV ของ NACARE โดยแบ่งเป็นช่วงภาพต่อเนื่อง (ภาพที่ถ่ายต่อกันอยู่ฝั่งเดียวกัน) เทียบกับการสุ่มรายภาพ
ใช้ hyperparameter เดียวกับ ml/train_classifier.py; ไม่เขียนทับ weights ของโครงงาน"""
import sys,re,json,random,time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import v2
from concurrent.futures import ThreadPoolExecutor
D=Path.home()/"NACARE/Dataset_Clean";OUT=Path(sys.argv[1]);dev="mps" if torch.backends.mps.is_available() else "cpu"
cl=sorted(d.name for d in D.iterdir() if d.is_dir());nat=lambda p:[int(t) if t.isdigit() else t for t in re.split(r"(\d+)",re.sub(r"_jpg\.rf\..*","",p.name))]
key=lambda p:[(0,t,"") if isinstance(t,int) else (1,0,t) for t in nat(p)]
F=[];Y=[];K=[]
NB=20  # จำนวนช่วงต่อคลาส
for i,c in enumerate(cl):
    f=sorted([p for p in (D/c).iterdir() if p.suffix.lower() in(".jpg",".png",".jpeg",".webp")],key=key)
    b=np.arange(len(f))*NB//len(f);o=np.random.RandomState(42+i).permutation(NB)
    F+=f;Y+=[i]*len(f);K+=[int(o[x]%5) for x in b]
Y=np.array(Y);K=np.array(K)
def ld(p): return np.asarray(Image.open(p).convert("RGB").resize((256,256),Image.BILINEAR))
with ThreadPoolExecutor(8) as e: X=torch.from_numpy(np.stack(list(e.map(ld,F)))).permute(0,3,1,2)
mean=torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1);sd=torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1)
aug=v2.Compose([v2.RandomResizedCrop(224,scale=(.75,1.),antialias=True),v2.RandomHorizontalFlip(),v2.RandomRotation(15),v2.ColorJitter(.2,.2,.15)])
rs=lambda x:(nn.functional.interpolate(x.to(dev).float()/255,224,mode="bilinear",antialias=False)-mean)/sd
def run(tr,te,seed=42):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    m=models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT);m.classifier[3]=nn.Linear(m.classifier[3].in_features,8);m.to(dev)
    n=np.bincount(Y[tr],minlength=8);w=1/n;w/=w.mean();crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=dev))
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=10)
    for ep in range(10):
        m.train();p=np.random.permutation(tr);
        with ThreadPoolExecutor(6) as e:
            B=[p[i:i+32] for i in range(0,len(p)-1,32)]
            for b,x in zip(B,e.map(lambda b:torch.stack([aug(X[j]) for j in b]),B)):
                x=(x.to(dev).float()/255-mean)/sd;opt.zero_grad();l=crit(m(x),torch.as_tensor(Y[b],device=dev));l.backward();opt.step()
        sch.step()
    m.eval()
    with torch.no_grad(): return torch.cat([m(rs(X[te[i:i+64]])).argmax(1).cpu() for i in range(0,len(te),64)]).numpy()
res={}
for mode in("group","random"):
    k=K if mode=="group" else np.random.RandomState(0).permutation(K)
    P=np.zeros(len(Y),int);acc=[]
    for f in range(5):
        t=time.time();te=np.where(k==f)[0];P[te]=run(np.where(k!=f)[0],te);acc.append(float((P[te]==Y[te]).mean()));print(mode,f,len(te),round(acc[-1],4),round(time.time()-t),"s",flush=True)
        cm=np.zeros((8,8),int)
        if f==4:
            np.add.at(cm,(Y,P),1);res[mode]={"classes":cl,"fold_acc":acc,"overall":float((P==Y).mean()),"cm":cm.tolist()};OUT.write_text(json.dumps(res,indent=1));print(res[mode],flush=True)
