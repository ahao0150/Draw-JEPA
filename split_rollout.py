"""用原第四、五、六阶段的留出素材做开放环路推演。初始帧是完整 1024 画布。"""
import json,time
import torch,numpy as np
from board import ROOT
from split_model import load_split
from world_model import load_world
from hd_cases import cases
from hd_brush import footprints
from world_rollout_test import parse,apply_range,PARENT
from split_baseline import OUT

@torch.inference_mode()
def run():
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    net=load_split(device=dev)
    old=load_world(device=dev)
    start=time.time()
    rows=[]
    for r in cases():
        doc=json.loads((PARENT/(r['id']+'.json')).read_text())
        background=np.array(list(bytes.fromhex(doc['strokes'][0]['color'][1:])),dtype='float32')/255
        canvas=np.full((1024**2,3),background,dtype='float32')
        actions=np.array([parse(op) for op in doc['strokes'][1:]],dtype='float32')
        off,at,alpha=footprints(actions[:,:6].copy())
        acc=0;episodes=[]
        for j in np.linspace(0,len(actions)-16,32).astype(int):
            apply_range(canvas,actions,off,at,alpha,acc,j)
            idx=np.concatenate([at[np.linspace(off[k],off[k+1]-1,24).round().astype(int)] for k in range(j,j+16)])
            xy=np.stack([idx%1024,idx//1024],1).astype('float32')+.5
            z=net.encode(torch.from_numpy(canvas).reshape(1,1024,1024,3).to(dev).permute(0,3,1,2))[1]
            initial=z[0].permute(1,2,0).reshape(-1,12)[torch.as_tensor(idx,device=dev)].cpu().numpy()
            before=canvas[idx].copy()
            states=[]
            for k in range(j,j+16):
                apply_range(canvas,actions,off,at,alpha,k,k+1)
                states.append(canvas[idx].copy())
            episodes.append((initial,before,xy,actions[j:j+16],np.stack(states)))
            acc=j+16
        z,rgb,xy,a,truth=[torch.from_numpy(np.stack(v)).to(dev) for v in zip(*episodes)]
        guesses={'sixth':old.probe(old.rollout(old.encoder(rgb),xy,a)),
                 'eighth':net.world.probe(net.world.rollout(z,xy,a)),
                 'sixth_delta':old.probe(old.rollout(old.encoder(rgb),xy,a)-old.encoder(rgb)[:,None])-old.probe.bias+rgb[:,None],
                 'eighth_delta':net.world.probe(net.world.rollout(z,xy,a)-z[:,None])-net.world.probe.color.bias+rgb[:,None],
                 'wrong':net.world.probe(net.world.rollout(z,xy,a.roll(1,0))),
                 'no_action':rgb[:,None].expand_as(truth)}
        row={'id':r['id'],'initial_sixth':float((old.probe(old.encoder(rgb)).clamp(0,1)-rgb).abs().mean()*255),
             'initial_eighth':float((net.world.probe(z).clamp(0,1)-rgb).abs().mean()*255)}
        for h in [1,4,8,16]:
            sub=(slice(None),h-1,slice(0,h*24))
            row[h]={k:float((p[sub].clamp(0,1)-truth[sub]).abs().mean()*255) for k,p in guesses.items()}
        print(r['id'],row[16],round(time.time()-start,1),flush=True)
        rows.append(row)
    means={h:{k:float(np.mean([v[h][k] for v in rows])) for k in guesses} for h in [1,4,8,16]}
    saved=json.loads((ROOT/'results/world/rollout.json').read_text())
    for h in means:assert abs(means[h]['sixth']-saved['real'][str(h)]['mae_255'])<.0001
    prev=json.loads((ROOT/'results/joint/rollout.json').read_text())
    for h in means:
        assert abs(means[h]['sixth']-prev['mean'][str(h)]['sixth'])<.0001
        for k in ['seventh','seventh_delta']:
            means[h][k]=prev['mean'][str(h)][k]
    print(means)
    OUT.mkdir(exist_ok=True,parents=True)
    initial={key:float(np.mean([v[key] for v in rows])) for key in ('initial_sixth','initial_eighth')}
    initial['initial_seventh']=prev['initial']['initial_seventh']
    (OUT/'rollout.json').write_text(json.dumps(dict(mean=means,initial=initial,episodes=256,rows=rows),indent=2))
if __name__=='__main__':run()
