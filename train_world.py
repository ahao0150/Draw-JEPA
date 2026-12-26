"""从 956 张训练照片生成有重叠的真实羽化笔转移，开放环路预测未来隐状态。"""
import argparse,copy,hashlib,json,math,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from world_model import ROOT,StrokeWorld,true_rollout
from hd_data import BASE,original,image

def data(device):
    rows=json.loads((BASE/'index.json').read_text())
    rows=[r for r in rows if r['split']=='train']
    def patches(r):
        assert hashlib.sha256(original(r).read_bytes()).hexdigest()==r['sha256']
        img=image(r)
        rng=np.random.default_rng(int(r['sha256'][:12],16))
        corners=rng.integers(0,1024-64+1,(16,2))
        return np.stack([np.asarray(img.crop((x,y,x+64,y+64))) for x,y in corners])
    with ThreadPoolExecutor(6) as pool:
        return torch.from_numpy(np.concatenate(list(pool.map(patches,rows)))).to(device)

def sample(bank,b,h,p):
    dev=bank.device
    def rand(*shape):return torch.rand(*shape,device=dev)
    def read(xy):
        px=xy.long().clamp(0,63)
        return bank[idx,px[...,1],px[...,0]].float()/255
    idx=torch.randint(len(bank),(b,1),device=dev)
    anchor=12+rand(b,1,2)*40
    # 不同笔宽、角度、重叠程度、位置和颜色。保留亚像素落点。
    span=rand(b,1,1)*20+3
    center=anchor+(rand(b,h,2)-.5)*span
    major=(1.1+rand(b,h,1)**1.5*23)
    minor=.78+(major-.78)*rand(b,h,1)
    angle=rand(b,h,1)*math.tau
    vec=major*torch.cat([angle.cos(),angle.sin()],-1)
    core=.02+.82*rand(b,h,1)**2
    tone=torch.where(rand(b,h,1)<.28,rand(b,h,3),read(center)+.15*torch.randn(b,h,3,device=dev))
    actions=torch.cat([center,vec,minor,core,tone.clamp(0,1)],-1)
    xy=(anchor+(rand(b,p,2)-.5)*(span+16)).floor().clamp(0,63)+.5
    start=read(xy)
    start=torch.lerp(start,rand(b,1,3),rand(b,1,1)**2)
    future=true_rollout(start,xy,actions)
    return start,xy,actions,future

def train(args):
    device=args.device
    torch.manual_seed(args.seed)
    if device=='cpu':torch.set_num_threads(5)
    net=StrokeWorld().to(device)
    target=copy.deepcopy(net.encoder).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0005)
    bank=data(device)
    args.out.mkdir(parents=True,exist_ok=True)
    cfg={**vars(args),'out':str(args.out),'parameters':sum(p.numel() for p in net.parameters()),
         'patches':len(bank),'index':hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest()}
    print(cfg,flush=True)
    log=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        h=4 if step<=350 else 8 if step<=1100 else 16
        lr=.00008+(args.lr-.00008)*(.5+.5*math.cos(math.pi*step/args.steps))
        optimizer.param_groups[0]['lr']=lr
        before,xy,action,after=sample(bank,args.batch,h,64)
        # 滚动状态中不注入真实未来帧。
        z=net.encoder(before)
        pred=net.rollout(z,xy,action)
        with torch.no_grad():
            goal=target(after)
            ref0=target(before)
            changed=(after-before[:,None]).abs().amax(-1,keepdim=True)
            w=1+7*(changed>.004).float()
        match=((pred-goal).square()*w).mean()
        actual_delta=torch.diff(torch.cat([ref0[:,None],goal],1),dim=1)
        predict_delta=torch.diff(torch.cat([z[:,None],pred],1),dim=1)
        dynamic=((actual_delta-predict_delta).square()*(1+15*(actual_delta.abs().amax(-1,keepdim=True)>.002))).mean()
        # 约束表征保留颜色和距离，防止全体隐状态坍缩。解码器仅对当前帧做辅助监督。
        anchors=torch.rand(2048,3,device=device)
        e=net.encoder(anchors)
        rec=F.mse_loss(net.probe(e),anchors)
        iso=F.mse_loss((e-e.roll(1,0)).square().mean(-1),(anchors-anchors.roll(1,0)).square().mean(-1))
        loss=match+1.5*dynamic+.6*rec+.25*iso
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        with torch.no_grad():
            for dst,src in zip(target.parameters(),net.encoder.parameters()):dst.lerp_(src,.04 if step<=500 else .015)
        if step==1 or step%100==0 or step==args.steps:
            with torch.no_grad():
                ratio=(pred-goal).square().sum()/(goal-ref0[:,None]).square().sum().clamp_min(1e-8)
                mae=(net.probe(pred[:,-1])-after[:,-1]).abs().mean()*255
            row=dict(step=step,horizon=h,loss=float(loss.detach()),latent=float(match.detach()),dynamic=float(dynamic.detach()),
                     relative_mse=float(ratio),last_mae=float(mae),seconds=round(time.perf_counter()-start,2))
            print(row,flush=True);log.append(row)
            (args.out/'training.json').write_text(json.dumps(dict(config=cfg,log=log),indent=2))
            if step%500==0 or step==args.steps:
                tmp=args.out/'world.tmp'
                torch.save(dict(weights=net.state_dict(),target=target.state_dict(),config=cfg,step=step),tmp)
                tmp.replace(args.out/'world.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--steps',type=int,default=4800)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=616)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--out',type=Path,default=ROOT/'models/world-retrained')
    train(p.parse_args())
