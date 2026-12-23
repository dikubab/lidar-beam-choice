"""Save encoder maps with LiDAR beams hidden (stored beam number, all sweeps, both sides). 32, 16 and 8 for training scenes (4 with the word train4); all of 32, 16, 8, 4, 1 for validation scenes."""
import sys,glob,os,time,pickle,numpy as np,torch; from concurrent.futures import ThreadPoolExecutor
from safe_load import load; from bevfusion_mac import *; from nus import *; from common import pack,dev
_ff=np.fromfile
def ff(*a,**k): x=_ff(*a,**k); q=x.reshape(-1,5); q[:,3]+=1000*q[:,4]; return x      # checked in beam_test.py: intensity is a whole number below 1000
np.fromfile=ff; torch.set_num_threads(4)
S={'b32':lambda r:r>=0,'b16':lambda r:r%2==0,'b8':lambda r:r%4==0,'b4':lambda r:r%8==0,'b1':lambda r:r==16}
if __name__=='__main__':
    N=Nus('../nuscenes-mini'); jobs=[(t,('b4',)) for t in N.split(False)] if 'train4' in sys.argv else [(t,('b32','b16','b8')) for t in N.split(False)]+[(t,tuple(S)) for t in N.split(True)]; [os.makedirs(f'../cache/{k}',exist_ok=True) for k in S]
    m=BEVFusion(); m.load_state_dict(load(glob.glob('../weights/*.pth')[0])); m.eval().to(dev); t0=time.time()
    def get(j):
        f=N.frame(j[0]); p=f['pts']; r=torch.div(p[:,3],1000,rounding_mode='floor'); p[:,3]-=1000*r; f['p']={k:p[S[k](r)] for k in j[1]}; f['vox']={k:voxelize(q) for k,q in f['p'].items()}; return f
    with ThreadPoolExecutor(3) as ex,torch.no_grad():
        q=[ex.submit(get,j) for j in jobs[:6]]
        for i,(t,ks) in enumerate(jobs):
            f=q.pop(0).result()
            if i+6<len(jobs): q.append(ex.submit(get,jobs[i+6]))
            x=m.img_neck(m.img_backbone(norm(f['img']).to(dev))); G=[f[k].to(dev) for k in('K','c2l','l2i','aug')]; meta={k:f[k] for k in('box','lab','n','rack','l2e')}
            for k in ks: pickle.dump((pack(m.view_transform(x,f['p'][k].to(dev),*G)),pack(m.pts_middle_encoder(*[v.to(dev) for v in f['vox'][k]])),meta),open(f'../cache/{k}/{t}.pkl','wb'))
    print(f'{len(jobs)} frames in {time.time()-t0:.0f} s',{k:len(os.listdir(f'../cache/{k}')) for k in S})
