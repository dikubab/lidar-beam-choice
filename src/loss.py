"""TransFusion head training loss, following mmdetection3d projects/BEVFusion/bevfusion/transfusion_head.py."""
import numpy as np,torch,torch.nn.functional as F; from scipy.optimize import linear_sum_assignment
def corners(b): c,s=np.cos(b[:,6]),np.sin(b[:,6]); u=np.array([[1,1],[-1,1],[-1,-1],[1,-1]])/2; x=u[None,:,0]*b[:,3:4]; y=u[None,:,1]*b[:,4:5]; return np.stack([b[:,:1]+x*c[:,None]-y*s[:,None],b[:,1:2]+x*s[:,None]+y*c[:,None]],-1)
def inside(p,b): d=p-b[...,None,:2]; c,s=np.cos(b[...,None,6]),np.sin(b[...,None,6]); return (abs(d[...,0]*c+d[...,1]*s)<=b[...,None,3]/2+1e-7)&(abs(-d[...,0]*s+d[...,1]*c)<=b[...,None,4]/2+1e-7)
def iou3d(a,b):
    """Rotated 3D overlap of every box in a with every box in b (z = centre)."""
    n,m=len(a),len(b); out=np.zeros((n,m)); near=np.hypot(a[:,None,0]-b[None,:,0],a[:,None,1]-b[None,:,1])<(np.hypot(a[:,3],a[:,4])[:,None]+np.hypot(b[:,3],b[:,4])[None])/2; i,j=near.nonzero()
    if not len(i): return out
    A,B=a[i],b[j]; ca,cb=corners(A),corners(B); r=np.roll(ca,-1,1)-ca; s=np.roll(cb,-1,1)-cb; w=cb[:,None]-ca[:,:,None]; x=lambda p,q:p[...,0]*q[...,1]-p[...,1]*q[...,0]; den=x(r[:,:,None],s[:,None]); ok=abs(den)>1e-9; d=np.where(ok,den,1); t=x(w,s[:,None])/d; u=x(w,r[:,:,None])/d
    P=np.concatenate([ca,cb,(ca[:,:,None]+t[...,None]*r[:,:,None]).reshape(len(i),16,2)],1); V=np.concatenate([inside(ca,B),inside(cb,A),(ok&(t>=0)&(t<=1)&(u>=0)&(u<=1)).reshape(len(i),16)],1)
    cnt=V.sum(1); cen=(P*V[...,None]).sum(1)/np.maximum(cnt,1)[:,None]; q=P-cen[:,None]; ang=np.where(V,np.arctan2(q[...,1],q[...,0]),1e9); o=ang.argsort(1); q=np.take_along_axis(q,o[...,None],1); idx=np.arange(24)[None]; valid=idx<cnt[:,None]; nxt=np.where(idx+1<cnt[:,None],idx+1,0); area=.5*abs((x(q,np.take_along_axis(q,nxt[...,None],1))*valid).sum(1))*(cnt>2)
    h=np.clip(np.minimum(A[:,2]+A[:,5]/2,B[:,2]+B[:,5]/2)-np.maximum(A[:,2]-A[:,5]/2,B[:,2]-B[:,5]/2),0,None); I=area*h; out[i,j]=I/(A[:,3:6].prod(1)+B[:,3:6].prod(1)-I); return out
def radius(h,w,o=.1):
    b=h+w; r1=(b+np.sqrt(b*b-4*w*h*(1-o)/(1+o)))/2; b2=2*b; r2=(b2+np.sqrt(b2*b2-16*(1-o)*w*h))/2; a=4*o; b3=-2*o*b; r3=(b3+np.sqrt(b3*b3-4*a*(o-1)*w*h))/2; return min(r1,r2,r3)
def targets(box,lab,n=180):
    h=np.zeros((10,n,n),np.float32)
    for b,c in zip(box,lab):
        r=max(2,int(radius(b[4]/.6,b[3]/.6))); x,y=int((b[0]+54)/.6),int((b[1]+54)/.6)
        if not(0<=x<n and 0<=y<n): continue
        g=np.exp(-(np.arange(-r,r+1)**2)/(2*((2*r+1)/6)**2)); g=np.outer(g,g); x0,x1,y0,y1=max(0,x-r),min(n,x+r+1),max(0,y-r),min(n,y+r+1); h[c,x0:x1,y0:y1]=np.maximum(h[c,x0:x1,y0:y1],g[x0-x+r:x1-x+r,y0-y+r:y1-y+r])
    e=np.concatenate([(box[:,:2]+54)/.6,box[:,2:3],np.log(box[:,3:6]),np.sin(box[:,6:7]),np.cos(box[:,6:7]),box[:,7:9]],1); return h,e
CW=[1.]*8+[.2]*2
def head_loss(r,boxes,labs):
    dev=r['heatmap'].device; B=len(boxes); pred=torch.cat([r[k] for k in('center','height','dim','rot','vel')],1).transpose(1,2); logit=r['heatmap'].transpose(1,2); P=pred.detach().float().cpu().numpy().astype(float); S=logit.detach().float().sigmoid().cpu().numpy().astype(float); H,T,M,C=[],np.zeros((B,200,10)),np.zeros((B,200)),np.full((B,200),10); ious=[]
    for i,(g,l) in enumerate(zip(boxes,labs)):
        h,e=targets(g,l); H.append(h)
        if not len(g): continue
        p=P[i]; d=np.concatenate([p[:,:2]*.6-54,p[:,2:3],np.exp(p[:,3:6].clip(-5,5)),np.arctan2(p[:,6:7],p[:,7:8])],1); s=S[i][:,l]; cc=(-np.log(s+1e-12)*.25*(1-s)**2+np.log(1-s+1e-12)*.75*s**2)*.15; rc=abs(d[:,None,:2]-g[None,:,:2]).sum(-1)/108*.25; I=iou3d(d,g); a,b=linear_sum_assignment(cc+rc-.25*I); T[i,a]=e[b]; M[i,a]=1; C[i,a]=l[b]; ious.append(I[a,b].mean())
    t=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32,device=dev); H,T,M=t(np.stack(H)),t(T),t(M); C=t(F.one_hot(torch.tensor(C),11)[...,:10].numpy()); np_=M.sum().clamp(min=1)
    q=r['dense_heatmap'].sigmoid().clamp(1e-4,1-1e-4); pos=H.eq(1); hl=-(torch.where(pos,(1-q)**2*q.log(),(1-H)**4*q**2*(1-q).log())).sum()/pos.sum().clamp(min=1)
    p=logit.sigmoid(); ce=F.binary_cross_entropy_with_logits(logit,C,reduction='none'); cl=(ce*(C*.25*(1-p)**2+(1-C)*.75*p**2)).sum()/np_; bl=((pred-T).abs()*M[...,None]*t(CW)).sum()/np_*.25
    return hl+cl+bl,dict(heatmap=hl.item(),cls=cl.item(),box=bl.item(),iou=float(np.mean(ious)) if ious else 0.)
