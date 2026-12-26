"""在未参与训练的第五阶段实际笔序上做 1/4/8/16 步开放环推演。"""
import copy,json
import torch,numpy as np
from numba import njit
from world_model import load_world,ROOT,true_rollout
from hd_brush import footprints
from hd_cases import cases

OUT=ROOT/'results/world'
PARENT=ROOT/'results/plan/fifth/5200'
def parse(s):
    (x,y),(a,b)=s['points']
    color=list(bytes.fromhex(s['color'][1:]))
    return [x,y,a-x,b-y,s['width']/2,s['core'],*(np.array(color)/255)]
@njit(cache=True)
def apply_range(canvas,actions,off,at,alpha,start,end):
    for j in range(start,end):
        for p in range(off[j],off[j+1]):
            for c in range(3):canvas[at[p],c]+=alpha[p]*(actions[j,c+6]-canvas[at[p],c])

def episodes(key):
    doc=json.loads((PARENT/(key+'.json')).read_text())
    first=doc['strokes'][0];rgb=np.array(list(bytes.fromhex(first['color'][1:])),dtype='float32')/255
    canvas=np.full((1024**2,3),rgb,dtype='float32')
    actions=np.array([parse(s) for s in doc['strokes'][1:]],dtype='float32')
    off,at,alpha=footprints(actions[:,:6].copy())
    acc=0;rows=[]
    for j in np.linspace(0,len(actions)-16,32).astype(int):
        apply_range(canvas,actions,off,at,alpha,acc,j)
        points=[]
        for k in range(j,j+16):
            assert off[k+1]>off[k]
            ids=np.linspace(off[k],off[k+1]-1,24).round().astype(int)
            points.append(at[ids])
        idx=np.concatenate(points)
        xy=np.stack([idx%1024,idx//1024],-1).astype('float32')+.5
        start=canvas[idx].copy()
        states=[]
        for k in range(j,j+16):
            apply_range(canvas,actions,off,at,alpha,k,k+1)
            states.append(canvas[idx].copy())
        rows.append((start,xy,actions[j:j+16],np.stack(states)))
        acc=j+16
    return tuple(torch.from_numpy(np.stack(values)) for values in zip(*rows))

@torch.inference_mode()
def stats(m,ema,data):
    start,xy,actions,truth=data
    z=m.encoder(start)
    pred=m.rollout(z,xy,actions)
    wrong=m.rollout(z,xy,actions.roll(1,0))
    wrong_ink=actions.clone()
    wrong_ink[...,6:]=1-actions[...,6:]
    inverted=m.rollout(z,xy,wrong_ink)
    goal=ema(truth)
    result={}
    for h in [1,4,8,16]:
        # 仅在前 h 笔所覆盖的采样点上计分，不用大量未改变的背景稀释误差。
        subset=(slice(None),h-1,slice(0,h*24))
        g=goal[subset]
        before=start[:,:h*24]
        y=truth[subset]
        def mse(a):return (a-g).square().mean().item()
        static=mse(z[:,:h*24])
        result[h]=dict(latent_mse=mse(pred[subset]),no_action_mse=static,wrong_action_mse=mse(wrong[subset]),
                     wrong_color_mse=mse(inverted[subset]),mae_255=float((m.probe(pred[subset]).clamp(0,1)-y).abs().mean()*255),
                     unchanged_mae_255=float((before-y).abs().mean()*255),
                     probe_floor=float((m.probe(m.encoder(y)).clamp(0,1)-y).abs().mean()*255))
    return result

def summarize(data):
    res={}
    for h in [1,4,8,16]:
        d={k:float(np.mean([row[h][k] for row in data])) for k in data[0][h]}
        d['relative_mse']=d['latent_mse']/d['no_action_mse']
        res[h]=d
    return res

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    m=load_world()
    ck=torch.load(ROOT/'models/world/world.pt',map_location='cpu',weights_only=True)
    ema=copy.deepcopy(m.encoder)
    ema.load_state_dict(ck['target'])
    real=[];overlap=[]
    for r in cases():
        start,xy,actions,truth=episodes(r['id'])
        assert (truth-true_rollout(start,xy,actions)).abs().max()<.0001
        real.append(stats(m,ema,(start,xy,actions,truth)))
        # 压力测试。把同一组真实笔形和颜色移到首笔附近，强制后笔覆盖前笔。
        # 取所有笔共有的一组空间点，复用首笔覆盖的24个点。
        torch.manual_seed(len(real)+91)
        act=actions.clone()
        act[:,:,:2]=act[:,0:1,:2]+(torch.rand(32,16,2)-.5)*act[:,0:1,4:5]*1.4
        shared=xy[:,:24].repeat(1,16,1)
        base=start[:,:24].repeat(1,16,1)
        overlap.append(stats(m,ema,(base,shared,act,true_rollout(base,shared,act))))
    results={'real':summarize(real),'overlap':summarize(overlap),'sequences':len(real)*32,'steps':16,'per_image':real}
    print('real',results['real'])
    print('overlap',results['overlap'])
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'rollout.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': run()
