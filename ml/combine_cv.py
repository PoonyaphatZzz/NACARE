"""python ml/combine_cv.py 42 43  ลองรวมคำตอบของโมเดล clean_* ที่เทรนแล้ว (ไม่เทรนเพิ่ม)"""
import csv, sys
import numpy as np
SICK=[0,1,2,5,6,7]; S={r["file"]:int(r["scene"]) for r in csv.DictReader(open("ml/scenes.csv",encoding="utf-8"))}
pad=lambda p: p if p.shape[1]==9 else np.c_[p,np.zeros(len(p))]
def load(a,s):
    d=np.load(f"ml/results/cv_clean_{a}_s{s}.npz"); y,f=d["y"],d["fold"]; o={}
    for k in("test","neg","neg2","wide"):
        if not any(f"{i}/{k}/p" in d for i in range(5)): continue
        o[k]=np.concatenate([pad(d[f"{i}/{k}/p"]) for i in range(5) if f"{i}/{k}/p" in d])
        if any(f"{i}/{k}/sim" in d for i in range(5)): o[k+"s"]=np.concatenate([d[f"{i}/{k}/sim"] for i in range(5) if f"{i}/{k}/p" in d])
    o["y"]=np.concatenate([y[f==i] for i in range(5)]); o["file"]=np.concatenate([d["files"][f==i] for i in range(5)]); return o
def gate(ans,g,t):  # คำตอบจาก ans, ถูกคัดออกเมื่อ g มั่นใจว่าไม่ใช่น้อยหน่าเกิน t
    p=ans.copy(); r=g[:,8]>t; p[r]=0; p[r,8]=1; return p
for s in map(int,sys.argv[1:]):
    m={a:load(a,s) for a in("base8","neg9","data2")}; b=m["base8"]
    for a in m: assert (m[a]["file"]==b["file"]).all() and all(len(m[a][k])==len(b[k]) for k in("neg","neg2"))
    y=b["y"]; sc=np.array([S[str(x)] for x in b["file"]])
    C={"base8 (เดิม)":lambda k:m["base8"][k],"neg9":lambda k:m["neg9"][k],"data2":lambda k:m["data2"][k],
     "base8+ด่าน neg9 .5":lambda k:gate(m["base8"][k],m["neg9"][k],.5),"base8+ด่าน data2 .5":lambda k:gate(m["base8"][k],m["data2"][k],.5),"base8+ด่าน data2 .9":lambda k:gate(m["base8"][k],m["data2"][k],.9),
     "neg9+ด่าน data2 .5":lambda k:gate(m["neg9"][k],m["data2"][k],.5),"neg9+ด่าน data2 .9":lambda k:gate(m["neg9"][k],m["data2"][k],.9),
     "เฉลี่ย base8,neg9":lambda k:(m["base8"][k]+m["neg9"][k])/2,"เฉลี่ย neg9,data2":lambda k:(m["neg9"][k]+m["data2"][k])/2,"เฉลี่ย 3 ตัว":lambda k:sum(m[a][k] for a in m)/3}
    print(f"\nseed {s}: recall6 | รายฉาก | โรคต่ำสุดเทียบเดิม | หลุด | หลุดพืชสวน | แสดงผล/ถูก | โรคถูกคัดออก")
    base=None
    for n,F in C.items():
        p=F("test"); q=p.argmax(1); ok=q==y; r=np.array([ok[y==c].mean() for c in range(8)]); base=r if base is None else base
        rs=np.mean([np.mean([ok[(y==c)&(sc==k)].mean() for k in np.unique(sc[y==c])]) for c in SICK])
        ref="neg9" if "neg9" in n else "base8" if "base8" in n else "data2"
        show=lambda p,k:(m[ref][k+"s"]>=.52)&(p.max(1)>=.65)&(p.argmax(1)!=8)
        a=show(p,"test"); print(f"{n:22s} {r[SICK].mean():.3f} | {rs:.3f} | {100*(r-base)[SICK].min():+.1f} | {show(F('neg'),'neg').mean():.3f} | {show(F('neg2'),'neg2').mean():.3f} | {a.mean():.3f}/{ok[a].mean():.3f} | {(q[np.isin(y,SICK)]==8).mean():.3f}")
        if "0/wide/p" in np.load(f"ml/results/cv_clean_data2_s{s}.npz"):
            w=F("wide").argmax(1); print(f"    ใบน้อยหน่าปกติบนต้น ({len(w)}): ถูกมองว่าไม่ใช่น้อยหน่า {(w==8).mean():.3f} มองเป็นโรค {np.isin(w,SICK).mean():.3f}")
        if n=="เฉลี่ย neg9,data2": print("    รายโรคเทียบเดิม (จุด)",dict(zip(["Anthracnose","Blank Canker","Diplodia Rot","Leaf spot on Leaves","Leaf spot on fruit","Mealy Bug"],np.round(100*(r-base)[SICK],1).tolist())))
