"""Same published model, different '4 beams' (both sides cut, all sweeps). 81 validation frames, no training."""
import os,glob,time,json,numpy as np,torch; from concurrent.futures import ThreadPoolExecutor
from safe_load import load; from bevfusion_mac import *; from nus import *; from ap import *; from common import dev
_ff=np.fromfile; ang=[]
def ff(*a,**k):
    x=_ff(*a,**k); q=x.reshape(-1,5)
    if len(ang)<20: e=np.degrees(np.arctan2(q[:,2],np.hypot(q[:,0],q[:,1]))); far=np.hypot(q[:,0],q[:,1])>3; ang.append([np.median(e[far&(q[:,4]==b)]) if (far&(q[:,4]==b)).any() else np.nan for b in range(32)])
    q[:,3]+=1000*q[:,4]; return x
np.fromfile=ff; torch.set_num_threads(4)
S={'horizon (FUTR3D) 18,20,22,24':(18,20,22,24),**{f'spread {o},{o+8},{o+16},{o+24}'+(' (MultiCorrupt)' if o==1 else ''):(o,o+8,o+16,o+24) for o in range(8)}}
N=Nus('../nuscenes-mini'); toks=N.split(True)[:int(os.environ.get('FRAMES',81))]; scene={t:n for n,_,t in N.frames}; m=BEVFusion(); m.load_state_dict(load(glob.glob('../weights/*.pth')[0])); m.eval().to(dev)
def get(t):
    f=N.frame(t); p=f['pts']; r=torch.div(p[:,3],1000,rounding_mode='floor'); p[:,3]-=1000*r; f['p']={k:p[torch.isin(r,torch.tensor(b,dtype=r.dtype))] for k,b in S.items()}; f['vox']={k:voxelize(q) for k,q in f['p'].items()}
    B=[b for b,n in zip(f['box'],f['n']) if n>0 and np.hypot(*b[:2])<50]; f['empty']={}
    for k,x in f['p'].items():
        x=x[:,:3].numpy(); e=0
        for b in B: d=x-b[:3]; c,s=np.cos(b[6]),np.sin(b[6]); e+=not((abs(d[:,0]*c+d[:,1]*s)<b[3]/2)&(abs(-d[:,0]*s+d[:,1]*c)<b[4]/2)&(abs(d[:,2])<b[5]/2)).any()
        f['empty'][k]=(e,len(B))
    return f
P={k:[] for k in S}; fr=[]; E={k:np.zeros(2) for k in S}; t0=time.time()
with ThreadPoolExecutor(4) as ex,torch.no_grad():
    pend=[ex.submit(get,t) for t in toks[:6]]
    for i in range(len(toks)):
        f=pend.pop(0).result()
        if i+6<len(toks): pend.append(ex.submit(get,toks[i+6]))
        x=m.img_neck(m.img_backbone(norm(f['img']).to(dev))); G=[f[k].to(dev) for k in('K','c2l','l2i','aug')]
        for k in S:
            c=m.view_transform(x,f['p'][k].to(dev),*G); l=m.pts_middle_encoder(*[v.to(dev) for v in f['vox'][k]]); b,s,a=decode({q:v.float().cpu() for q,v in m.bbox_head(m.pts_neck(m.pts_backbone(m.fusion_layer(c,l)))).items()}); P[k].append((b[0].numpy().astype(float),s[0].numpy(),a[0].numpy())); E[k]+=f['empty'][k]
        fr.append({k:f[k] for k in('box','lab','n','rack','l2e')})
A=np.nanmedian(ang,0); print(f'{len(toks)} frames in {time.time()-t0:.0f} s; measured angle of beams 18,20,22,24:',A[[18,20,22,24]].round(2)); sc=sorted(set(scene[t] for t in toks)); R={}
print(f"{'beams kept':34s}  mAP   "+'  '.join(sc)+'   objects with no points')
for k in S:
    v=summary(evaluate(P[k],fr))[1]; per=[summary(evaluate([P[k][i] for i,t in enumerate(toks) if scene[t]==s],[fr[i] for i,t in enumerate(toks) if scene[t]==s]))[1] for s in sc]; e=E[k][0]/E[k][1]
    R[k]=dict(mAP=v,per_scene=per,empty=e); print(f'{k:34s}  {v:4.1f}   '+'  '.join(f'{a:10.1f}' for a in per)+f'   {100*e:5.0f}%')
len(toks)==81 and json.dump(R,open('../results/beam_sets.json','w'),indent=1,default=float)
