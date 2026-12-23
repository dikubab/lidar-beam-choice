"""Shared pieces: device choice, saved encoder maps, batches and scoring."""
import os,sys,glob,json,time,pickle,zlib,numpy as np,torch; from concurrent.futures import ThreadPoolExecutor
from safe_load import load; from bevfusion_mac import *; from nus import Nus; from ap import *; from loss import head_loss
C='../cache'; dev=os.environ.get('DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
def pack(x): x=x[0].float().cpu(); s=(x.abs().amax((1,2),keepdim=True).clamp(min=1e-6)/127); return zlib.compress((x/s).round().to(torch.int8).numpy().tobytes(),1),s.numpy(),tuple(x.shape)
def read(kind,t):
    c,l,m=pickle.load(open(f'{C}/{kind}/{t}.pkl','rb')); f=lambda z:(torch.from_numpy(np.frombuffer(bytearray(zlib.decompress(z[0])),np.int8).reshape(z[2])),torch.from_numpy(z[1])); return f(c),f(l),m
def batch(items): up=lambda j:torch.stack([i[j][0] for i in items]).to(dev).float()*torch.stack([i[j][1] for i in items]).to(dev); return up(0),up(1),[i[2] for i in items]
def test(net,toks,kinds=('b32','b16','b8','b4','b1')):
    net.eval(); out={}
    with torch.no_grad():
        for k in kinds:
            P,F_=[],[]
            for i in range(0,len(toks),4):
                c,l,m=batch([read(k,t) for t in toks[i:i+4]]); b,s,y=decode({q:v.float().cpu() for q,v in net(c,l).items()}); P+=[(b[j].numpy().astype(float),s[j].numpy(),y[j].numpy()) for j in range(len(m))]; F_+=m
            out[k]=round(float(summary(evaluate(P,F_))[1]),1)
    net.train(); return out
