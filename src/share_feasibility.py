"""공유 실험의 가능성 점검. 1번 실험이 저장한 합성 영상 200장과 검증 데이터만 쓴다 (docs/plan_share.md 6절)."""
import numpy as np
from common import *
from multiprocessing import Pool
from scipy import stats
def job(a):
    s,nb=a; torch.set_num_threads(1)
    x,y=load_split("train"); xv,yv=load_split("val")
    big=balanced_subset(y,1000+nb,s); f=np.load(f"results/main/s{s}_N1000.npz"); A=f["idx"]
    B=np.array([i for i in big if i not in set(A)]); assert len(B)==nb and not set(B)&set(A)
    syn=torch.from_numpy(f["samples"].astype("f4")); ys=torch.arange(200)//100
    ra=np.concatenate([A[y[A]==0][:100],A[y[A]==1][:100]])
    au=lambda X,Y: metrics(yv,predict(train_classifier(X,Y,s,True,steps=1000),xv))["auc"]
    return s,nb,au(x[B],y[B]),au(torch.cat([x[B],syn]),torch.cat([y[B],ys])),au(torch.cat([x[B],x[ra]]),torch.cat([y[B],y[ra]]))
if __name__=="__main__":
    with Pool(4) as p: R=p.map(job,[(s,n) for n in (25,50) for s in range(20,30)],chunksize=1)
    for n in (25,50):
        r=np.array([q[2:] for q in R if q[1]==n]); print("B",n,"C,E(syn200),U(real200) mean",r.mean(0).round(4))
        for nm,k in (("E-C",1),("U-C",2)):
            d=r[:,k]-r[:,0]; ci=stats.ttest_1samp(d,0).confidence_interval(.95); print("  ",nm,d.round(3),f"{d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] {(d>0).sum()}/10 sd {d.std(ddof=1):.4f}")
