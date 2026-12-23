"""Compare the rewritten parts with independent references."""
import glob,torch,torchvision; from safe_load import load; from bevfusion_mac import *
torch.manual_seed(0); m=BEVFusion(); m.load_state_dict(load(glob.glob('../weights/*.pth')[0])); m.eval()
with torch.no_grad():
    # 1. Swin-T against torchvision
    tv=torchvision.models.swin_t(weights=None).eval(); sd=m.img_backbone.state_dict(); new={}
    for k,v in tv.state_dict().items():
        p=k.split('.')
        if p[0]!='features': new[k]=v; continue
        i=int(p[1])
        if i==0: q={'0':'patch_embed.projection','2':'patch_embed.norm'}[p[2]]+'.'+p[3]
        elif i%2==0: q=f'stages.{i//2-1}.downsample.'+'.'.join(p[2:])
        else:
            r='.'.join(p[3:]); r=r.replace('attn.','attn.w_msa.').replace('mlp.0','ffn.layers.0.0').replace('mlp.3','ffn.layers.1'); q=f'stages.{i//2}.blocks.{p[2]}.{r}'
        w=sd[q]
        if 'relative_position_index' in q: w=w.reshape(v.shape); print('position index identical' if torch.equal(w,v) else 'position index DIFFERS') if q.startswith('stages.0.blocks.0') else 0
        if '.downsample.' in q:   # torchvision orders the 2x2 patch as (0,0),(1,0),(0,1),(1,1) blocks of channels; this model as channel-major row order
            C=w.shape[-1]//4; perm=torch.cat([torch.arange(C)*4+j for j in (0,2,1,3)]); w=w[...,perm]
        new[k]=w
    tv.load_state_dict(new); x=torch.randn(2,3,256,704); a=m.img_backbone(x); y=x; o=[]
    for i,l in enumerate(tv.features):
        y=l(y)
        if i in (3,5,7): o.append(getattr(m.img_backbone,f'norm{len(o)+1}')(y).permute(0,3,1,2))
    for i,(p,q) in enumerate(zip(a,o)): print('Swin level',i,'max difference',f'{(p-q).abs().max():.1e}','of',f'{q.abs().max():.1f}')
    # 2. sparse convolutions against dense 3D convolution
    z=(24,20,13); occ=torch.rand(z)<.06; c=occ.nonzero(); c=c[torch.randperm(len(c))]
    for name,l in (('same-size',m.pts_middle_encoder.encoder_layers.encoder_layer1[0].conv1),('downsample pad 1',m.pts_middle_encoder.encoder_layers.encoder_layer1[2][0]),('downsample pad 1,1,0',m.pts_middle_encoder.encoder_layers.encoder_layer3[2][0]),('final height',m.pts_middle_encoder.conv_out[0])):
        f=torch.randn(len(c),l.weight.shape[-1]); d=torch.zeros(*z,f.shape[1]); d[c[:,0],c[:,1],c[:,2]]=f
        D=F.conv3d(d.permute(3,0,1,2)[None],l.weight.permute(0,4,1,2,3),stride=l.st,padding=l.pad)[0].permute(1,2,3,0); O,oc,os=l(f,c,z)
        r=D[oc[:,0],oc[:,1],oc[:,2]]; rest=D.clone(); rest[oc[:,0],oc[:,1],oc[:,2]]=0
        print('sparse',name,os==tuple(D.shape[:3]),'max difference',f'{(O-r).abs().max():.1e}','| dense output elsewhere',f'{rest.abs().max():.1e}' if not l.sub else 'n/a')
