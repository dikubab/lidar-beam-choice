"""Fine-tune published BEVFusion with beams hidden. Encoders frozen. usage: finetune.py seed epochs [generous]"""
import sys,json,time; from common import *
KINDS=('b32','b16','b8','b4','b1')
class Pub(nn.Module):       # published weights everywhere, fusion layer included
    def __init__(s):
        super().__init__(); w=load(glob.glob('../weights/*.pth')[0]); s.f,s.b,s.n,s.h=Fuser(),Second(),SecFPN(),Head()
        for m,p in((s.f,'fusion_layer.'),(s.b,'pts_backbone.'),(s.n,'pts_neck.'),(s.h,'bbox_head.')): m.load_state_dict({k[len(p):]:v for k,v in w.items() if k.startswith(p)})
    def forward(s,c,l): return s.h(s.n(s.b(s.f(c,l))))
    def train(s,mode=True):     # keep stored normalisation statistics (batch of 4 is small)
        super().train(mode); [m.eval() for m in s.modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d))]; return s
if __name__=='__main__':
    seed,ep=int(sys.argv[1]),int(sys.argv[2]); gen='generous' in sys.argv; TR=('b4',)*3 if gen else ('b32','b16','b8'); LR=2e-4 if gen else 2e-4*4/32       # published rate for batch 32, scaled to batch 4
    N=Nus('../nuscenes-mini'); tr,va=N.split(False),N.split(True); torch.manual_seed(seed); r=np.random.default_rng(seed); net=Pub().to(dev); before=test(net,va,KINDS); print('before',before,flush=True)
    o=torch.optim.AdamW(net.parameters(),LR,weight_decay=.01); spe=len(tr)//4; sch=torch.optim.lr_scheduler.OneCycleLR(o,LR,total_steps=spe*ep,pct_start=.2); log=[]; t0=time.time()
    with ThreadPoolExecutor(3) as ex:
        for e in range(ep):
            ix=r.permutation(len(tr))[:spe*4]; jobs=[[(TR[r.integers(3)],tr[i]) for i in ix[j:j+4]] for j in range(0,len(ix),4)]; get=lambda js:[read(*x) for x in js]; q=[ex.submit(get,j) for j in jobs[:4]]; S=[]
            for n in range(len(jobs)):
                it=q.pop(0).result()
                if n+4<len(jobs): q.append(ex.submit(get,jobs[n+4]))
                c,l,m=batch(it); B,L=[],[]
                for f in m: k=(f['n']>0)&(abs(f['box'][:,:2])<54).all(1); B.append(f['box'][k]); L.append(f['lab'][k])
                loss,d=head_loss(net(c,l),B,L); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),35); o.step(); o.zero_grad(); sch.step(); assert np.isfinite(sum(d.values())); S.append(list(d.values()))
            S=np.array(S); log.append([[round(float(x),3) for x in S[:20].mean(0)],[round(float(x),3) for x in S[-20:].mean(0)]]); print('pass',e+1,'loss parts first 20 / last 20 steps',log[-1],f'{time.time()-t0:.0f} s',flush=True)
    after=test(net,va,KINDS); print('after ',after); json.dump(dict(seed=seed,epochs=ep,lr=LR,before=before,after=after,log=log),open(f'../results/beams-finetune-s{seed}-e{ep}{"-generous" if gen else ""}.json','w')); torch.save(net.state_dict(),f'../cache/beams-finetune-s{seed}-e{ep}{"-generous" if gen else ""}.pt')
