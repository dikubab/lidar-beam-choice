"""BEVFusion (camera+LiDAR) inference in plain PyTorch: no CUDA, mmcv or spconv.
Re-implements OpenMMLab mmdetection3d projects/BEVFusion (Apache-2.0); same parameter names so its weights load strictly."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
PC=(-54.,-54.,-5.,54.,54.,3.); VS=(.075,.075,.2); GRID=(1440,1440,41)
CLS=['car','truck','construction_vehicle','bus','trailer','barrier','motorcycle','bicycle','pedestrian','traffic_cone']

# ---------- camera: Swin-T ----------
class WMSA(nn.Module):
    def __init__(s,d,h,w=7):
        super().__init__(); s.h=h; s.w=w
        s.relative_position_bias_table=nn.Parameter(torch.zeros((2*w-1)**2,h)); s.register_buffer('relative_position_index',torch.zeros(w*w,w*w,dtype=torch.long))
        s.qkv=nn.Linear(d,3*d); s.proj=nn.Linear(d,d)
    def forward(s,x,mask):
        B,N,C=x.shape; q,k,v=s.qkv(x).reshape(B,N,3,s.h,C//s.h).permute(2,0,3,1,4)
        a=(q*(C//s.h)**-.5)@k.transpose(-2,-1)+s.relative_position_bias_table[s.relative_position_index.view(-1)].view(N,N,-1).permute(2,0,1)[None]
        if mask is not None: a=(a.view(B//len(mask),len(mask),s.h,N,N)+mask[None,:,None]).view(-1,s.h,N,N)
        return s.proj((a.softmax(-1)@v).transpose(1,2).reshape(B,N,C))
class Attn(nn.Module):
    def __init__(s,d,h): super().__init__(); s.w_msa=WMSA(d,h)
class FFN(nn.Module):
    def __init__(s,d,hid,act): super().__init__(); s.layers=nn.Sequential(nn.Sequential(nn.Linear(d,hid),act),nn.Linear(hid,d))
    def forward(s,x): return x+s.layers(x)
def win(x,w): B,H,W,C=x.shape; return x.view(B,H//w,w,W//w,w,C).permute(0,1,3,2,4,5).reshape(-1,w*w,C)
class Block(nn.Module):
    def __init__(s,d,h,shift):
        super().__init__(); s.norm1=nn.LayerNorm(d); s.attn=Attn(d,h); s.norm2=nn.LayerNorm(d); s.ffn=FFN(d,4*d,nn.GELU()); s.shift=shift
    def forward(s,x):
        B,H,W,C=x.shape; w=7; sh=s.shift; y=F.pad(s.norm1(x),(0,0,0,(-W)%w,0,(-H)%w)); h,v=y.shape[1:3]; mask=None
        if sh:
            y=torch.roll(y,(-sh,-sh),(1,2)); m=torch.zeros(1,h,v,1,device=x.device); c=0
            for a in (slice(0,-w),slice(-w,-sh),slice(-sh,None)):
                for b in (slice(0,-w),slice(-w,-sh),slice(-sh,None)): m[:,a,b]=c; c+=1
            m=win(m,w).squeeze(-1); m=m[:,None]-m[:,:,None]; mask=torch.zeros_like(m).masked_fill(m!=0,-100.)
        y=s.attn.w_msa(win(y,w),mask).view(B,h//w,v//w,w,w,C).permute(0,1,3,2,4,5).reshape(B,h,v,C)
        if sh: y=torch.roll(y,(sh,sh),(1,2))
        x=x+y[:,:H,:W]; return s.ffn_res(x)
    def ffn_res(s,x): return x+s.ffn.layers(s.norm2(x))
class Merge(nn.Module):
    def __init__(s,d): super().__init__(); s.norm=nn.LayerNorm(4*d); s.reduction=nn.Linear(4*d,2*d,bias=False)
    def forward(s,x):
        B,H,W,C=x.shape; y=F.unfold(x.permute(0,3,1,2),2,stride=2).transpose(1,2); return s.reduction(s.norm(y)).view(B,H//2,W//2,2*C)
class Stage(nn.Module):
    def __init__(s,d,h,n,down): super().__init__(); s.blocks=nn.ModuleList(Block(d,h,3*(i%2)) for i in range(n)); s.downsample=Merge(d) if down else None
class Swin(nn.Module):
    def __init__(s):
        super().__init__(); s.patch_embed=nn.Module(); s.patch_embed.projection=nn.Conv2d(3,96,4,4); s.patch_embed.norm=nn.LayerNorm(96)
        s.stages=nn.ModuleList(Stage(96*2**i,3*2**i,n,i<3) for i,n in enumerate((2,2,6,2)))
        for i in (1,2,3): setattr(s,f'norm{i}',nn.LayerNorm(96*2**i))
    def forward(s,x):
        x=s.patch_embed.norm(s.patch_embed.projection(x).permute(0,2,3,1)); out=[]
        for i,st in enumerate(s.stages):
            for b in st.blocks: x=b(x)
            if i: out.append(getattr(s,f'norm{i}')(x).permute(0,3,1,2))
            if st.downsample is not None: x=st.downsample(x)
        return out
class CM(nn.Module):
    def __init__(s,i,o,k,nd=2):
        super().__init__(); s.conv=(nn.Conv2d if nd==2 else nn.Conv1d)(i,o,k,padding=k//2,bias=False); s.bn=(nn.BatchNorm2d if nd==2 else nn.BatchNorm1d)(o)
    def forward(s,x): return F.relu(s.bn(s.conv(x)))
class Neck(nn.Module):
    def __init__(s): super().__init__(); s.lateral_convs=nn.ModuleList([CM(448,256,1),CM(1152,256,1)]); s.fpn_convs=nn.ModuleList([CM(256,256,3),CM(256,256,3)])
    def forward(s,f):
        f=list(f)
        for i in (1,0): f[i]=s.fpn_convs[i](s.lateral_convs[i](torch.cat([f[i],F.interpolate(f[i+1],size=f[i].shape[2:],mode='bilinear',align_corners=False)],1)))
        return f[0]

# ---------- camera to bird's-eye view ----------
def cbr(*l):
    m=[]
    for i,o,k,st,b in l: m+=[nn.Conv2d(i,o,k,st,k//2,bias=b),nn.BatchNorm2d(o),nn.ReLU()]
    return m
class View(nn.Module):
    def __init__(s):
        super().__init__()
        for n,sh,t in (('dx',(3,),torch.float),('bx',(3,),torch.float),('nx',(3,),torch.long),('frustum',(118,32,88,3),torch.float)): setattr(s,n,nn.Parameter(torch.zeros(sh,dtype=t),requires_grad=False))
        s.dtransform=nn.Sequential(*cbr((1,8,1,1,True),(8,32,5,4,True),(32,64,5,2,True)))
        s.depthnet=nn.Sequential(*cbr((320,256,3,1,True),(256,256,3,1,True)),nn.Conv2d(256,198,1))
        s.downsample=nn.Sequential(*cbr((80,80,3,1,False),(80,80,3,2,False),(80,80,3,1,False)))
    def forward(s,x,pts,K,c2l,l2i,aug):
        """One frame. x (6,256,32,88); K,c2l,l2i,aug (6,4,4); l2i maps LiDAR to the original image."""
        n=len(x); dev=x.device; p=pts[:,:3].T; c=l2i[:,:3,:3]@p+l2i[:,:3,3:]; dist=c[:,2].clone(); z=c[:,2:].clamp(1e-5,1e5)
        c=torch.cat([c[:,:2]/z,z],1); c=aug[:,:3,:3]@c+aug[:,:3,3:]; u,v=c[:,0],c[:,1]; on=(v<256)&(v>=0)&(u<704)&(u>=0)
        d=torch.zeros(n,1,256,704,device=dev)
        for i in range(n): d[i,0,v[i,on[i]].long(),u[i,on[i]].long()]=dist[i,on[i]]
        g=(s.frustum[None]-aug[:,None,None,None,:3,3]); g=torch.einsum('nij,ndhwj->ndhwi',torch.inverse(aug[:,:3,:3]),g)
        g=torch.cat([g[...,:2]*g[...,2:],g[...,2:]],-1); g=torch.einsum('nij,ndhwj->ndhwi',c2l[:,:3,:3]@torch.inverse(K[:,:3,:3]),g)+c2l[:,None,None,None,:3,3]
        y=s.depthnet(torch.cat([s.dtransform(d),x],1)); y=(y[:,:118].softmax(1)[:,None]*y[:,118:,None]).permute(0,2,3,4,1).reshape(-1,80)
        g=((g-(s.bx-s.dx/2))/s.dx).long().reshape(-1,3); X,Y,Z=s.nx.tolist(); k=((g>=0)&(g<s.nx)).all(1); g=g[k]
        out=torch.zeros(X*Y*Z,80,device=dev,dtype=y.dtype).index_add_(0,g[:,2]*X*Y+g[:,0]*Y+g[:,1],y[k])
        return s.downsample(out.view(1,Z*X,Y,80).permute(0,3,1,2)) if Z==1 else None

# ---------- LiDAR: voxels and sparse 3D convolution ----------
def voxelize(p,max_pts=10,max_vox=160000):
    """Mean of the first max_pts points in each voxel, voxels in first-seen order."""
    lo=p.new_tensor(PC[:3]); vs=p.new_tensor(VS); g=torch.floor((p[:,:3]-lo)/vs).long(); size=torch.tensor([1440,1440,40]); k=((g>=0)&(g<size)).all(1); p,g=p[k],g[k]
    key=((g[:,0]*1440+g[:,1])*40+g[:,2]).numpy(); _,first,inv=np.unique(key,return_index=True,return_inverse=True); order=np.argsort(first); rank=np.empty_like(order); rank[order]=np.arange(len(order)); vid=rank[inv.reshape(-1)]
    srt=np.argsort(vid,kind='stable'); sv=vid[srt]; start=np.searchsorted(sv,np.arange(len(order))); nth=np.arange(len(sv))-start[sv]
    ok=torch.from_numpy((nth<max_pts)&(sv<max_vox)); srt=torch.from_numpy(srt)[ok]; sv=torch.from_numpy(sv)[ok]; n=min(len(order),max_vox)
    f=torch.zeros(n,p.shape[1]).index_add_(0,sv,p[srt]); cnt=torch.bincount(sv,minlength=n)[:,None]
    return f/cnt, g[torch.from_numpy(first[order][:n])]
class SConv(nn.Module):
    """Weight (out,kx,ky,kz,in). Submanifold: output sites = input sites. Otherwise every site a kernel can reach."""
    def __init__(s,i,o,k=(3,3,3),st=(1,1,1),pad=(1,1,1),sub=True): super().__init__(); s.weight=nn.Parameter(torch.zeros(o,*k,i)); s.k,s.st,s.pad,s.sub=k,st,pad,sub
    def forward(s,f,c,size,cache=None):
        dev=f.device; off=torch.stack(torch.meshgrid(*[torch.arange(n) for n in s.k],indexing='ij'),-1).view(-1,3).to(dev); st,pad=(torch.tensor(t,device=dev) for t in (s.st,s.pad))
        S=torch.tensor(size,device=dev); key=lambda q,z:(q[...,0]*z[1]+q[...,1])*z[2]+q[...,2]
        if s.sub: oc,osize=c,size
        else:
            osize=tuple((n+2*p-k)//t+1 for n,p,k,t in zip(size,s.pad,s.k,s.st)); O=torch.tensor(osize,device=dev)
            q=c[:,None]+pad-off; ok=(q%st==0).all(-1); q=torch.div(q,st,rounding_mode='floor'); ok&=((q>=0)&(q<O)).all(-1); u=torch.unique(key(q,O)[ok]); oc=torch.stack([u//(O[1]*O[2]),u//O[2]%O[1],u%O[2]],1)
        nb=cache.get('nb') if (cache is not None and s.sub) else None
        if nb is None:
            q=oc[:,None]*st-pad+off; ok=((q>=0)&(q<S)).all(-1); sk,si=key(c,S).sort(); t=key(q,S); j=torch.searchsorted(sk,t).clamp(max=len(sk)-1); nb=torch.where(ok&(sk[j]==t),si[j],len(c))
            if cache is not None and s.sub: cache['nb']=nb
        o=F.pad(f,(0,0,0,1))[nb.view(-1)].view(len(oc),-1)@s.weight.view(len(s.weight),-1).T
        return o,oc,osize
bn1=lambda n:nn.BatchNorm1d(n,eps=1e-3)
class SB(nn.Module):
    def __init__(s,d): super().__init__(); s.conv1=SConv(d,d); s.bn1=bn1(d); s.conv2=SConv(d,d); s.bn2=bn1(d)
    def forward(s,f,c,z,ca): y=F.relu(s.bn1(s.conv1(f,c,z,ca)[0])); return F.relu(f+s.bn2(s.conv2(y,c,z,ca)[0]))
class Lidar(nn.Module):
    def __init__(s):
        super().__init__(); s.conv_input=nn.Sequential(SConv(5,16),bn1(16),nn.ReLU()); s.encoder_layers=nn.Module(); ch=(16,32,64,128)
        for i,d in enumerate(ch):
            m=[SB(d),SB(d)]
            if i<3: m.append(nn.Sequential(SConv(d,ch[i+1],st=(2,2,2),pad=(1,1,0) if i==2 else (1,1,1),sub=False),bn1(ch[i+1]),nn.ReLU()))
            s.encoder_layers.add_module(f'encoder_layer{i+1}',nn.Sequential(*m))
        s.conv_out=nn.Sequential(SConv(128,128,(1,1,3),(1,1,2),(0,0,0),False),bn1(128),nn.ReLU())
    def forward(s,f,c,z=GRID):
        def run(m,f,c,z,ca=None): f,c,z=m[0](f,c,z,ca); return m[2](m[1](f)),c,z
        ca={}; f,c,z=run(s.conv_input,f,c,z,ca); s.sizes=[len(c)]
        for m in s.encoder_layers.children():
            for b in m[:2]: f=b(f,c,z,ca)
            if len(m)==3: f,c,z=run(m[2],f,c,z); ca={}; s.sizes.append(len(c))
        f,c,z=run(s.conv_out,f,c,z); out=f.new_zeros(z[2],z[0],z[1],128); out[c[:,2],c[:,0],c[:,1]]=f
        return out.permute(3,0,1,2).reshape(1,128*z[2],z[0],z[1])

# ---------- fusion, 2D backbone, detection head ----------
class Fuser(nn.Sequential):
    def __init__(s): super().__init__(nn.Conv2d(336,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU())
    def forward(s,cam,lid): return super().forward(torch.cat([cam,lid],1))
bn2=lambda n:nn.BatchNorm2d(n,eps=1e-3)
class Second(nn.Module):
    def __init__(s):
        super().__init__(); f=lambda i,o,st:nn.Sequential(*[l for j in range(6) for l in (nn.Conv2d(i if j==0 else o,o,3,st if j==0 else 1,1,bias=False),bn2(o),nn.ReLU())]); s.blocks=nn.ModuleList([f(256,128,1),f(128,256,2)])
    def forward(s,x): a=s.blocks[0](x); return a,s.blocks[1](a)
class SecFPN(nn.Module):
    def __init__(s): super().__init__(); s.deblocks=nn.ModuleList([nn.Sequential(nn.Conv2d(128,256,1,bias=False),bn2(256),nn.ReLU()),nn.Sequential(nn.ConvTranspose2d(256,256,2,2,bias=False),bn2(256),nn.ReLU())])
    def forward(s,f): return torch.cat([d(x) for d,x in zip(s.deblocks,f)],1)
class MHA(nn.Module):
    def __init__(s): super().__init__(); s.attn=nn.MultiheadAttention(128,8,batch_first=True)
class Pos(nn.Module):
    def __init__(s): super().__init__(); s.position_embedding_head=nn.Sequential(nn.Conv1d(2,128,1),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,128,1))
    def forward(s,p): return s.position_embedding_head(p.transpose(1,2)).transpose(1,2)
class Dec(nn.Module):
    def __init__(s): super().__init__(); s.self_attn=MHA(); s.cross_attn=MHA(); s.ffn=FFN(128,256,nn.ReLU()); s.norms=nn.ModuleList(nn.LayerNorm(128) for _ in range(3)); s.self_posembed=Pos(); s.cross_posembed=Pos()
    def forward(s,q,k,qp,kp):
        qp=s.self_posembed(qp); kp=s.cross_posembed(kp)
        q=s.norms[0](q+s.self_attn.attn(q+qp,q+qp,q+qp,need_weights=False)[0]); q=s.norms[1](q+s.cross_attn.attn(q+qp,k+kp,k+kp,need_weights=False)[0]); return s.norms[2](s.ffn(q))
class Head(nn.Module):
    def __init__(s):
        super().__init__(); s.shared_conv=nn.Conv2d(512,128,3,padding=1); s.heatmap_head=nn.Sequential(CM(128,128,3),nn.Conv2d(128,10,3,padding=1)); s.class_encoding=nn.Conv1d(10,128,1); s.decoder=nn.ModuleList([Dec()])
        s.prediction_heads=nn.ModuleList([nn.ModuleDict({n:nn.Sequential(CM(128,64,1,1),nn.Conv1d(64,o,1)) for n,o in dict(center=2,height=1,dim=3,rot=2,vel=2,heatmap=10).items()})])
    def forward(s,x):
        x=s.shared_conv(x); B,C,X,Y=x.shape; logits=s.heatmap_head(x); h=logits.detach().sigmoid(); m=F.max_pool2d(h,3,1,1); m[:,:,[0,-1]]=0; m[:,:,:,[0,-1]]=0; m[:,8:]=h[:,8:]; h=(h*(h==m)).flatten(2)
        t=h.flatten(1).argsort(-1,descending=True)[:,:200]; cl=t//(X*Y); ix=t%(X*Y); f=x.flatten(2)
        gx,gy=torch.meshgrid(torch.arange(X,device=x.device)+.5,torch.arange(Y,device=x.device)+.5,indexing='ij'); bp=torch.stack([gx,gy],-1).view(1,-1,2).expand(B,-1,-1)
        hot=F.one_hot(cl,10).transpose(1,2).float(); q=f.gather(2,ix[:,None].expand(-1,C,-1))+s.class_encoding(hot); qp=bp.gather(1,ix[...,None].expand(-1,-1,2))
        q=s.decoder[0](q.transpose(1,2),f.transpose(1,2),qp,bp).transpose(1,2); r={k:v(q) for k,v in s.prediction_heads[0].items()}; r['center']=r['center']+qp.transpose(1,2)
        r['score']=r['heatmap'].sigmoid()*h.gather(2,ix[:,None].expand(-1,10,-1))*hot; r['dense_heatmap']=logits; return r
def decode(r):
    sc,lb=r['score'].max(1); c=r['center']*.6-54; d=r['dim'].exp(); yaw=torch.atan2(r['rot'][:,:1],r['rot'][:,1:]); return torch.cat([c,r['height'],d,yaw,r['vel']],1).transpose(1,2),sc,lb   # z = box centre
class BEVFusion(nn.Module):
    def __init__(s): super().__init__(); s.img_backbone=Swin(); s.img_neck=Neck(); s.view_transform=View(); s.pts_middle_encoder=Lidar(); s.fusion_layer=Fuser(); s.pts_backbone=Second(); s.pts_neck=SecFPN(); s.bbox_head=Head()
