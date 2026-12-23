"""nuScenes frames in the form BEVFusion expects, without the official toolkit. Boxes are in the LiDAR frame: x,y,z(centre),l,w,h,yaw,vx,vy."""
import json,collections,numpy as np,torch; from PIL import Image; from bevfusion_mac import CLS,PC
CAT={'movable_object.barrier':'barrier','vehicle.bicycle':'bicycle','vehicle.bus.bendy':'bus','vehicle.bus.rigid':'bus','vehicle.car':'car','vehicle.construction':'construction_vehicle','vehicle.motorcycle':'motorcycle','human.pedestrian.adult':'pedestrian','human.pedestrian.child':'pedestrian','human.pedestrian.construction_worker':'pedestrian','human.pedestrian.police_officer':'pedestrian','movable_object.trafficcone':'traffic_cone','vehicle.trailer':'trailer','vehicle.truck':'truck'}
CAMS=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']; MINI_VAL=('scene-0103','scene-0916')
def rot(q): w,x,y,z=np.array(q)/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def pose(r): T=np.eye(4); T[:3,:3]=rot(r['rotation']); T[:3,3]=r['translation']; return T
inv=np.linalg.inv
class Nus:
    def __init__(s,root,ver='v1.0-mini'):
        s.root=root+'/'; J=lambda n:json.load(open(f'{root}/{ver}/{n}.json')); by=lambda n:{r['token']:r for r in J(n)}
        s.sd,s.cs,s.ep,s.sm,s.an=by('sample_data'),by('calibrated_sensor'),by('ego_pose'),by('sample'),by('sample_annotation'); sen=by('sensor'); cat=by('category'); ins=by('instance'); sc=by('scene')
        s.key=collections.defaultdict(dict); s.anns=collections.defaultdict(list)
        for d in s.sd.values():
            if d['is_key_frame']: s.key[d['sample_token']][sen[s.cs[d['calibrated_sensor_token']]['sensor_token']]['channel']]=d
        for a in s.an.values(): a['cat']=cat[ins[a['instance_token']]['category_token']]['name']; s.anns[a['sample_token']].append(a)
        s.frames=sorted(((sc[m['scene_token']]['name'],m['timestamp'],t) for t,m in s.sm.items())); s.desc={c['name']:c['description'] for c in sc.values()}
    def split(s,val): return [t for n,_,t in s.frames if (n in MINI_VAL)==val]
    def vel(s,a):
        p,n=s.an.get(a['prev']),s.an.get(a['next'])
        if not p and not n: return np.zeros(3)
        f,l=p or a,n or a; dt=(s.sm[l['sample_token']]['timestamp']-s.sm[f['sample_token']]['timestamp'])/1e6
        return (np.array(l['translation'])-f['translation'])/dt if dt<=1.5*(2 if p and n else 1) else np.zeros(3)
    def frame(s,tok,images=True):
        k=s.key[tok]; L=k['LIDAR_TOP']; l2e=pose(s.cs[L['calibrated_sensor_token']]); e2g=pose(s.ep[L['ego_pose_token']]); g2l=inv(e2g@l2e); o={'l2e':l2e}
        rd=lambda d:np.fromfile(s.root+d['filename'],np.float32).reshape(-1,5).copy(); p=rd(L); p[:,4]=0; P=[p]; d=L
        for _ in range(9):
            if not d['prev']: break
            d=s.sd[d['prev']]; q=rd(d); q=q[~((abs(q[:,0])<1)&(abs(q[:,1])<1))]; T=g2l@pose(s.ep[d['ego_pose_token']])@pose(s.cs[d['calibrated_sensor_token']]); q[:,:3]=q[:,:3]@T[:3,:3].T+T[:3,3]; q[:,4]=(L['timestamp']-d['timestamp'])/1e6; P.append(q)
        if len(P)==1: P+= [p[~((abs(p[:,0])<1)&(abs(p[:,1])<1))]]*9
        p=np.concatenate(P); o['pts']=torch.from_numpy(p[((p[:,:3]>PC[:3])&(p[:,:3]<PC[3:])).all(1)].astype(np.float32))
        if images:
            im,K_,c2l=[],[],[]
            for c in CAMS:
                d=k[c]; r=s.cs[d['calibrated_sensor_token']]; K=np.eye(4); K[:3,:3]=r['camera_intrinsic']; K_.append(K); c2l.append(g2l@pose(s.ep[d['ego_pose_token']])@pose(r)); im.append(np.array(Image.open(s.root+d['filename']).convert('RGB').resize((768,432)).crop((32,176,736,432))))
            aug=np.eye(4); aug[0,0]=aug[1,1]=.48; aug[:2,3]=(-32,-176); T=lambda x:torch.tensor(np.stack(x),dtype=torch.float32); o.update(img=T(im),K=T(K_),c2l=T(c2l),l2i=T([a@inv(b) for a,b in zip(K_,c2l)]),aug=T([aug]*6))
        b,lab,n,rack=[],[],[],[]
        for a in s.anns[tok]:
            M=g2l@pose(a); w,l,h=a['size']
            if a['cat']=='static_object.bicycle_rack': rack.append((inv(M),l,w,h))
            if a['cat'] in CAT: v=g2l[:3,:3]@s.vel(a); b.append([*M[:3,3],l,w,h,np.arctan2(M[1,0],M[0,0]),v[0],v[1]]); lab.append(CLS.index(CAT[a['cat']])); n.append(a['num_lidar_pts']+a['num_radar_pts'])
        o.update(box=np.array(b).reshape(-1,9),lab=np.array(lab,int),n=np.array(n,int),rack=rack); return o
norm=lambda im:((im-torch.tensor([123.675,116.28,103.53]))/torch.tensor([58.395,57.12,57.375])).permute(0,3,1,2)
