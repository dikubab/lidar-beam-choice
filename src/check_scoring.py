import numpy as np,torch; from nus import *; from ap import *; from loss import *
rng=np.random.default_rng(0)
# overlap: known answers, then random boxes against brute-force sampling
a=np.array([[0,0,0,4,2,1.5,0.]]); f=lambda *b:iou3d(a,np.array([b],float))[0,0]
print('overlap: same',round(f(0,0,0,4,2,1.5,0),4),'(1) | turned 180',round(f(0,0,0,4,2,1.5,np.pi),4),'(1) | half shifted',round(f(2,0,0,4,2,1.5,0),4),'(0.3333) | turned 90',round(f(0,0,0,4,2,1.5,np.pi/2),4),'(0.3333) | half height',round(f(0,0,.75,4,2,1.5,0),4),'(0.3333)')
A=np.c_[rng.uniform(-1,1,(30,3)),rng.uniform(1,4,(30,3)),rng.uniform(-3,3,30)]; I=iou3d(A,A[::-1]); w=0; p=rng.uniform(-6,6,(200000,3))
for i in range(30):
    b=A[::-1][i]; q=lambda b:inside(p[None,:,:2],b[None])[0]&(abs(p[:,2]-b[2])<b[5]/2); x,y=q(A[i]),q(b); w=max(w,abs((x&y).sum()/(x|y).sum()-I[i,i]))
print('overlap: worst gap from random-point estimate over 30 pairs',round(w,3))
N=Nus('../nuscenes-mini'); V=[N.frame(t,images=False) for t in N.split(True)[::4]]; tr=[N.frame(t,images=False) for t in N.split(False)[::40]]
print('frames',len(N.split(False)),'train,',len(N.split(True)),'validation')
def say(n,p): r=evaluate(p,V); print(f'{n}: mean over all 10 types {summary(r)[0]:.1f}, over types present {summary(r)[1]:.1f}')
L=[(v['box'][v['n']>0],rng.random((v['n']>0).sum()),v['lab'][v['n']>0]) for v in V]; say('scorer: labels used as predictions (expect 100)',L); say('shifted 0.7 m (expect 75)',[(b+np.array([.7]+[0]*8),s,l) for b,s,l in L]); say('shifted 5 m (expect about 0)',[(b+np.array([5.]+[0]*8),s,l) for b,s,l in L]); say('no predictions (expect 0)',[(b[:0],s[:0],l[:0]) for b,s,l in L])
# labels must sit on LiDAR points: compare the count inside each box from one scan with the dataset's own count
x=[];
for t in N.split(True)[5::20]:
    v=N.frame(t,images=False); q=v['pts'].numpy(); q=q[q[:,4]==0]
    for b,n,an in zip(v['box'],v['n'],[a for a in N.anns[t] if a['cat'] in CAT]):
        if max(abs(b[:2]))<50 and abs(b[2])<2: x.append((an['num_lidar_pts'],(inside(q[None,:,:2],b[None])[0]&(abs(q[:,2]-b[2])<=b[5]/2)).sum()))
x=np.array(x); print('median difference',np.median(abs(x[:,0]-x[:,1])),'largest',abs(x[:,0]-x[:,1]).max(),'points'); print('points in boxes: dataset',x[:,0].sum(),'mine',x[:,1].sum(),'| exact matches',f'{(x[:,0]==x[:,1]).mean():.0%} of {len(x)} boxes')
g=tr[0]; k=(g['n']>0)&(abs(g['box'][:,:2])<54).all(1); b,l=g['box'][k],g['lab'][k]; h,e=targets(b,l); r=dict(dense_heatmap=torch.logit(torch.tensor(h)[None].clamp(1e-6,1-1e-6)),heatmap=torch.full((1,10,200),-12.)); q=np.zeros((200,10)); q[:len(b)]=e; q[len(b):,:2]=-50
r['heatmap'][0,l,np.arange(len(b))]=12.; q=torch.tensor(q,dtype=torch.float32).T[None]; r.update(center=q[:,:2],height=q[:,2:3],dim=q[:,3:6],rot=q[:,6:8],vel=q[:,8:]); T,d=head_loss(r,[b],[l]); print('loss with perfect predictions: box',round(d['box'],4),'cls',round(d['cls'],4),'overlap',round(d['iou'],3),'(expect 0, 0, 1)')
