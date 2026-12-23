"""Official nuScenes average precision (detection_cvpr_2019 rules): distance matching at 0.5/1/2/4 m, range, empty-box and bike-rack filters."""
import numpy as np; from bevfusion_mac import CLS
RNG=dict(car=50,truck=50,bus=50,trailer=50,construction_vehicle=50,pedestrian=40,motorcycle=40,bicycle=40,traffic_cone=30,barrier=30); R=np.array([RNG[c] for c in CLS])
def keep(box,lab,fr,n=None):
    if not len(box): return np.zeros(0,bool)
    e=box[:,:3]@fr['l2e'][:3,:3].T+fr['l2e'][:3,3]; k=np.hypot(e[:,0],e[:,1])<R[lab]
    if n is not None: k&=n>0
    for M,l,w,h in fr['rack']:
        q=box[:,:3]@M[:3,:3].T+M[:3,3]; k&=~(((abs(q)<=np.array([l,w,h])/2).all(1))&np.isin(lab,[CLS.index('bicycle'),CLS.index('motorcycle')]))
    return k
def evaluate(preds,frames):
    """preds: list of (box,score,label) per frame. Returns {class: (AP, number of labelled boxes)}."""
    res={}; G=[]; P=[]
    for (b,s,l),f in zip(preds,frames): k=keep(f['box'],f['lab'],f,f['n']); G.append((f['box'][k],f['lab'][k])); k=keep(b,l,f); P.append((b[k],s[k],l[k]))
    for c,name in enumerate(CLS):
        g=[b[l==c][:,:2] for b,l in G]; npos=sum(map(len,g)); cand=[(s_,i,xy) for i,(b,s,l) in enumerate(P) for s_,xy in zip(s[l==c],b[l==c][:,:2])]; cand.sort(key=lambda t:-t[0]); a=[]
        for th in (.5,1,2,4):
            if not npos or not cand: a.append(0.); continue
            used=[np.zeros(len(x),bool) for x in g]; tp=np.zeros(len(cand))
            for j,(_,i,xy) in enumerate(cand):
                if len(g[i]):
                    d=np.hypot(*(g[i]-xy).T); d[used[i]]=np.inf; m=d.argmin()
                    if d[m]<th: used[i][m]=True; tp[j]=1
            t=np.cumsum(tp); pr=np.interp(np.linspace(0,1,101),t/npos,t/np.arange(1,len(t)+1),right=0)[11:]-.1 if t[-1] else np.zeros(1); a.append(float(pr.clip(0).mean()/.9))
        res[name]=(100*np.mean(a),npos)
    return res
summary=lambda r:(np.mean([a for a,_ in r.values()]),np.mean([a for a,n in r.values() if n]))
