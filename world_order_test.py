"""可控重叠任务。给出四个固定的动作和目标画面，推断画笔的落笔顺序。"""
import json,itertools
import torch
import numpy as np
from PIL import Image,ImageDraw
from world_model import load_world,true_rollout,ROOT
from evaluate import font

OUT=ROOT/'results/world'

def sequences(net,start,xy,act,goal):
    # 分支之间不重新编码，也不接触实际中间画面。分别比较束宽 1、4、24。
    z0=net.encoder(start)
    target=net.encoder(goal)
    result={}
    B,A,_=act.shape
    gates=net.effect(xy[:,None],act)
    row=torch.arange(B)[:,None]
    for width in [1,4,24]:
        z=z0[:,None]
        used=torch.zeros(B,1,A,dtype=torch.bool)
        order=torch.empty(B,1,0,dtype=torch.long)
        for i in range(A):
            future=net.step(z[:,:,None],gates[:,None],act[:,None,:,6:9])
            cost=(future-target[:,None,None]).square().mean((-1,-2)).masked_fill(used,torch.inf)
            k=min(width,z.shape[1]*(A-i))
            idx=cost.flatten(1).topk(k,largest=False).indices
            parent=idx//A;chosen=idx%A
            z=future[row,parent,chosen]
            order=torch.cat([order[row,parent],chosen.unsqueeze(-1)],2)
            used=used[row,parent]|(torch.arange(A)==chosen[...,None])
        result[width]=order[:,0]
    return result

def visualize(net,actions,ideal,greedy,bcolor):
    size=224
    xy=torch.stack(torch.meshgrid(torch.arange(size),torch.arange(size),indexing='xy'),-1).reshape(1,-1,2).float()+.5
    initial=bcolor.reshape(1,1,3).expand(1,size**2,3)
    acts=actions.clone()
    acts[:,:5]*=size/32
    acts=acts.unsqueeze(0)
    predictions=net.probe(net.rollout(net.encoder(initial),xy,acts[:,ideal]))
    real=true_rollout(initial,xy,acts[:,ideal])
    single=true_rollout(initial,xy,acts[:,greedy])
    sheet=Image.new('RGB',(1120,906),'#f1f4fb')
    d=ImageDraw.Draw(sheet)
    d.text((26,18),'遮挡顺序测试   /   四笔合成任务',font=font(28,True),fill='#172242')
    d.text((26,62),'同一组动作和目标，仅改变顺序。第一行是目标顺序的执行过程，最右为最终画面。',font=font(17),fill='#485377')
    for i,(label,frames) in enumerate([('目标顺序回放',real),('四步预测解码',predictions),('单步策略回放',single)]):
        y=145+i*248
        d.text((79,y+110),label,font=font(17,True),fill='#425072',anchor='mm')
        for j in range(4):
            x=156+j*238
            if i==0:d.text((x+112,114),f'第 {j+1} 笔',font=font(18,True),anchor='mm',fill='#333b68')
            img=(frames[0,j].reshape(size,size,3)*255).clip(0,255).round().byte().numpy()
            sheet.paste(Image.fromarray(img),(x,y))
    sheet.save(OUT/'order.png')

@torch.inference_mode()
def run():
    net=load_world()
    torch.set_num_threads(5)
    torch.manual_seed(9406)
    n=256
    xy=torch.stack(torch.meshgrid(torch.arange(32),torch.arange(32),indexing='xy'),-1).reshape(1,-1,2).float()+.5
    xy=xy.expand(n,-1,-1)
    init=.83+.17*torch.rand(n,1,3)
    start=init.expand(n,1024,3)
    loc=11+10*torch.rand(n,4,2)
    theta=torch.rand(n,4,1)*torch.pi
    axes=torch.cat([theta.cos(),theta.sin()],-1)*(8+6*torch.rand(n,4,1))
    act=torch.cat([loc,axes,3+4*torch.rand(n,4,1),.12+.65*torch.rand(n,4,1),torch.rand(n,4,3)],-1)
    order=torch.rand(n,4).argsort(1)
    row=torch.arange(n)[:,None]
    goal=true_rollout(start,xy,act[row,order])[:,-1]
    outputs=[];examples=None
    for i in range(0,n,8):
        sel=slice(i,i+8)
        outputs.append(sequences(net,start[sel],xy[sel],act[sel],goal[sel]))
    stats={}
    for k in (1,4,24):
        picked=torch.cat([o[k] for o in outputs])
        final=true_rollout(start,xy,act[row,picked])[:,-1]
        err=(goal-final).abs().mean((1,2))*255
        stats[k]=dict(exact_order=int((picked==order).all(1).sum()),mae=float(err.mean()),
                      equivalent=int((err<.01).sum()))
        if k==1:greedy=picked
        if k==4:
            indices=((picked==order).all(1)&(greedy!=order).any(1)).nonzero().flatten()
            if len(indices):
                idx=int(indices[0])
                visualize(net,act[idx],order[idx],greedy[idx],init[idx])
                examples=dict(id=idx,target=order[idx].tolist(),beam4=picked[idx].tolist(),greedy=greedy[idx].tolist())
    print(stats,examples)
    (OUT/'order.json').write_text(json.dumps(dict(n=n,seed=9406,results=stats,example=examples),indent=2))
if __name__=='__main__':run()
