"""Load a checkpoint without letting it run code: only tensor-rebuilding names are allowed."""
import collections, pickle, types, torch
OK = {('collections','OrderedDict'):collections.OrderedDict,
      ('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
      ('torch._utils','_rebuild_parameter'):torch._utils._rebuild_parameter}
for n in ('FloatStorage','LongStorage','IntStorage','HalfStorage','DoubleStorage','BoolStorage','ByteStorage'):
    OK[('torch',n)] = getattr(torch,n)
class Inert:
    def __init__(self,*a,**k): pass
    def __setstate__(self,s): pass
    def __call__(self,*a,**k): return Inert()
    def append(self,*a): pass
    def extend(self,*a): pass
    def __setitem__(self,*a): pass
blocked=set()
class U(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) in OK: return OK[(m,n)]
        blocked.add(m+'.'+n); return Inert
pm=types.ModuleType('restricted'); pm.Unpickler=U; pm.load=lambda f,**k:U(f,**k).load(); pm.__name__='restricted'
def load(path):
    c=torch.load(path,map_location='cpu',weights_only=False,pickle_module=pm)
    s=c['state_dict']; assert all(isinstance(v,torch.Tensor) for v in s.values())
    return s
if __name__=='__main__':
    import sys
    s=load(sys.argv[1]); print(len(s),'tensors',round(sum(v.numel() for v in s.values())/1e6,1),'M; stand-ins for',sorted(blocked))
    for k,v in s.items():
        if 'img_backbone.stages' in k and 'stages.0.blocks.0' not in k and 'downsample' not in k: continue
        if 'num_batches' in k: continue
        print(k,tuple(v.shape))
