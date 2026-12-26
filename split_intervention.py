"""保持局部 RGB 和动作完全相同，只交换骨干上下文，比较两代的颜色串扰。"""
import json
import torch
import numpy as np
from PIL import Image
from joint_model import load_joint
from split_model import load_split
from split_baseline import OUT,HD
from hd_cases import cases

@torch.inference_mode()
def run():
    torch.manual_seed(813)
    torch.set_num_threads(4)
    nets={'seventh':load_joint(),'eighth':load_split()}
    data=[]
    for r in cases():
        im=torch.from_numpy(np.array(Image.open(HD/'inputs'/(r['id']+'.png')).convert('RGB'),dtype='float32')/255)
        pos=torch.randint(0,961,(16,2)).tolist()
        rgb=torch.stack([im[y:y+64,x:x+64] for x,y in pos])
        # 位于同一局部，比较改变视觉上下文对颜色读出的影响，不改变观察色或待执行动作。
        xy=torch.rand(16,128,2)*32+16
        px=xy.long()
        centers=torch.rand(16,16,2)*20+22
        angles=torch.rand(16,16,1)*torch.pi
        axes=torch.cat([angles.cos(),angles.sin()],-1)*12
        act=torch.cat([centers,axes,1+5*torch.rand(16,16,1),.1+.4*torch.rand(16,16,1),torch.rand(16,16,3)],-1)
        row={'id':r['id']}
        for k,net in nets.items():
            image=rgb.permute(0,3,1,2)
            h=net.visual.predict(1-image)
            def project(features):
                if k=='seventh':
                    state=net.world.encoder(rgb)+.06*net.project(features).permute(0,2,3,1)
                else:state=net.world_state(features,image).permute(0,2,3,1)
                z=state[torch.arange(16)[:,None],px[...,1],px[...,0]]
                seq=net.world.rollout(z,xy,act)
                return torch.cat([z[:,None],seq],1)
            a=project(h)
            b=project(h.roll(1,0))
            assert (a-b).abs().max()>0
            delta=(net.world.probe(a)-net.world.probe(b)).abs().mean((0,2,3))*255
            row[k]=[float(delta[i]) for i in (0,1,4,8,16)]
            if k=='eighth':assert delta.max()==0
        data.append(row)
    stats={k:np.mean([r[k] for r in data],axis=0).tolist() for k in nets}
    print(stats)
    (OUT/'intervention.json').write_text(json.dumps(dict(seed=813,crops=128,steps=[0,1,4,8,16],mae=stats,rows=data),indent=2))

if __name__=='__main__':run()
