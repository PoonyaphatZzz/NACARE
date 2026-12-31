"""python ml/analyze_cv.py ml/results/cv_neg9_s42.npz [ไฟล์อื่น...]  ไฟล์แรกเป็นฐานเปรียบเทียบ"""
import sys
from pathlib import Path
import numpy as np

SICK = [0, 1, 2, 5, 6, 7]  # เรียงตามชื่อโฟลเดอร์; 3, 4 คือผลปกติและใบปกติ


def stats(path):
    d = np.load(path); y, fold = d["y"], d["fold"]; o = {"fold_sick": [], "fold_acc": []}; P, S, Y, NP, NS = [], [], [], [], []
    for f in range(5):
        if f"{f}/test/p" not in d: break
        p, t = d[f"{f}/test/p"], y[fold == f]; q = p.argmax(1)
        o["fold_acc"].append((q == t).mean()); o["fold_sick"].append(np.mean([(q[t == c] == c).mean() for c in SICK]))
        P.append(p); S.append(d[f"{f}/test/sim"]); Y.append(t); NP.append(d[f"{f}/neg/p"]); NS.append(d[f"{f}/neg/sim"])
    P, S, Y, NP, NS = map(np.concatenate, (P, S, Y, NP, NS)); q = P.argmax(1)
    show = lambda p, s: (s >= .52) & (p.max(1) >= .65) & (p.argmax(1) != 8)
    o["recall"] = np.array([(q[Y == c] == c).mean() for c in range(8)])
    pr = np.array([(Y[q == c] == c).mean() for c in range(8)]); o["f1"] = (2 * pr * o["recall"] / (pr + o["recall"])).mean()
    a, b = show(P, S), show(NP, NS); o["shown"], o["leak"], o["acc_shown"] = a.mean(), b.mean(), (q[a] == Y[a]).mean()
    # เทียบที่สัดส่วนภาพน้อยหน่าที่แสดงผลเท่ากัน (90%) เพื่อไม่ให้โมเดลที่ปฏิเสธทุกอย่างดูดีเกินจริง
    sc = lambda p, s: np.where(s >= .52, p[:, :8].max(1), 0); o["leak@90"] = (sc(NP, NS) >= np.quantile(sc(P, S), .10)).mean()
    o["cm"] = np.array([[(q[Y == c] == k).sum() for k in range(9)] for c in range(8)]); return o, [str(c) for c in d["classes"]]


if __name__ == "__main__":
    base = None
    for f in sys.argv[1:]:
        o, names = stats(f); base = base or o; n = len(o["fold_sick"])
        print(f"\n{Path(f).stem} ({n} fold)  acc {np.mean(o['fold_acc']):.4f} SD {np.std(o['fold_acc'], ddof=1) if n > 1 else 0:.4f}  F1 {o['f1']:.3f}")
        print(f"  recall 6 โรค {np.mean(o['fold_sick']):.4f}  ราย fold {np.round(o['fold_sick'], 3)}  ชนะฐาน {sum(a > b for a, b in zip(o['fold_sick'], base['fold_sick']))}/{n}")
        print(f"  หลุด {o['leak']:.3f}  น้อยหน่าที่แสดงผล {o['shown']:.3f} (ถูก {o['acc_shown']:.3f})  หลุดเมื่อแสดงผล 90% {o['leak@90']:.3f}")
        d = np.load(f); z = [(d[f"{i}/neg2/p"], d[f"{i}/neg2/sim"]) for i in range(n) if f"{i}/neg2/p" in d]
        if z: q, t = map(np.concatenate, zip(*z)); print(f"  พืชอื่นในสวนชุดใหม่ ({len(q)}) หลุด {((t >= .52) & (q.max(1) >= .65) & (q.argmax(1) != 8)).mean():.3f}")
        print("  " + "  ".join(f"{c} {r:.3f}" for c, r in zip(names, o["recall"]))); print(o["cm"])
