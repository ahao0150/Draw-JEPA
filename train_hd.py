"""1024 画布训练，保留全图像素间距的随机局部块。"""
import argparse,copy,hashlib,json,math,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from board import ROOT
from hd_data import BASE,original,image
from hd_model import HDJEPA,teacher
from train_photo import targets,avg

def bank_data(dev):
    rows=json.loads((BASE/'index.json').read_text())
    train=sorted([r for r in rows if r['split']=='train'],key=lambda r:-min(r['size']))
    assert len(train)>637 and not {r['id'] for r in train}&{r['id'] for r in rows if r['split']!='train'}
    def load(r):
        if hashlib.sha256(original(r).read_bytes()).hexdigest()!=r['sha256']:raise ValueError(r['id'])
        return torch.from_numpy(np.array(image(r)))
    bank=torch.empty((len(train),1024,1024,3),device=dev,dtype=torch.uint8)
    with ThreadPoolExecutor(6) as pool:
        for i,x in enumerate(pool.map(load,train)):
            bank[i].copy_(x)
    return bank,sum(min(r['size'])>=1024 for r in train)

def sample(bank,native,b,step):
    dev=bank.device
    size=128
    idx=torch.randint(len(bank),(b,1,1),device=dev)
    idx[:b//3]=torch.randint(native,(b//3,1,1),device=dev)
    y,x=torch.randint(1025-size,(2,b,1,1),device=dev)
    axis=torch.arange(size,device=dev)
    rng=lambda:torch.rand(b,1,1,device=dev)
    horiz=torch.where(rng()>.5,axis,127-axis)
    rgb=bank[idx,y+axis[:,None],x+horiz].permute(0,3,1,2).float()/255
    rgb=(rgb.pow((.78+.46*rng()).unsqueeze(1))*(.9+.2*torch.rand(b,3,1,1,device=dev))).clamp(0,1)
    y=targets(rgb)
    # 较宽窗口内的无向边缘、连续性和过渡带用于控制柔边笔的长短轴和密度。
    d=y[:,1:3]*2-1
    structure=avg(d*y[:,:1],7)/(.02+avg(y[:,:1],7))
    coherence=torch.linalg.vector_norm(structure,dim=1,keepdim=True).clamp(0,1)
    energy=avg(y[:,11:12],5)
    softness=(1-energy).square()*(1-.7*coherence)
    y=torch.cat([y,(structure+1)/2,coherence,softness],1)
    mask=F.interpolate((torch.rand(b,1,32,32,device=dev)>.015).float(),scale_factor=4)
    x=(1-rgb+torch.randn_like(rgb)*.0015).clamp_(0,1)*mask
    return x.contiguous(memory_format=torch.channels_last),y.contiguous(memory_format=torch.channels_last)

def loss_fn(pred,y):
    p=pred.float()
    d=(p-y).square()
    w=1+y[:,:1]+1.5*y[:,11:12]
    base=(w*(d[:,:4].mean(1,True)+d[:,4:8].mean(1,True)+d[:,8:12].mean(1,True)+1.5*d[:,12:].mean(1,True))).mean()
    diff=p[:,4:7]-y[:,4:7]
    return base+.25*((diff[:,:,1:]-diff[:,:,:-1]).abs().mean()+(diff[:,:,:,1:]-diff[:,:,:,:-1]).abs().mean())

def run(args):
    torch.manual_seed(args.seed)
    dev=args.device
    cuda=dev=='cuda'
    if not cuda:torch.set_num_threads(6)
    cfg={**vars(args),'out':str(args.out)}
    net=HDJEPA(init=True).to(dev,memory_format=torch.channels_last)
    online=teacher().to(dev,memory_format=torch.channels_last)
    ema=copy.deepcopy(online).requires_grad_(False).eval()
    cfg['parameters']=sum(p.numel() for p in net.parameters())
    cfg['parent']=hashlib.sha256((ROOT/'models/photo/photo.pt').read_bytes()).hexdigest()
    cfg['index']=hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest()
    bank,native=bank_data(dev)
    cfg['native']=native
    cfg['images']=len(bank)
    print(cfg,flush=True)
    opt=torch.optim.AdamW([*net.parameters(),*online.parameters()],lr=args.lr,weight_decay=.01,fused=cuda)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda)
    args.out.mkdir(parents=True,exist_ok=True)
    src=[p for p in online.state_dict().values() if p.is_floating_point()]
    dst=[p for p in ema.state_dict().values() if p.is_floating_point()]
    stats=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        lr=.000035+(args.lr-.000035)*min(step/100,1)*(.5+.5*math.cos(math.pi*step/args.steps))
        opt.param_groups[0]['lr']=lr
        x,y=sample(bank,native,args.batch,step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev,enabled=cuda):
            z=net.predict(x)
            za=online(y)
            with torch.no_grad():zt=ema(y)
            pred,aux=net.decoder(torch.cat([z,za],0)).chunk(2)
        latent=((1-F.cosine_similarity(z.float(),zt.float(),dim=1))*(1+F.avg_pool2d(y[:,:1],2)[:,0])).mean()
        main=loss_fn(pred,y)
        loss=main+.4*loss_fn(aux,y)+.065*latent
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.05 if step<=120 else .01)
        if step==1 or step%100==0 or step==args.steps:
            row=dict(step=step,loss=float(loss.detach()),field=float(main.detach()),latent=float(latent.detach()),
                     seconds=round(time.perf_counter()-start,2))
            print(row,flush=True)
            stats.append(row)
            (args.out/'training.json').write_text(json.dumps(dict(config=cfg,log=stats),indent=2))
            if step%400==0 or step==args.steps:
                temp=args.out/'hd.tmp'
                torch.save(dict(weights=net.state_dict(),step=step,config=cfg),temp)
                temp.replace(args.out/'hd.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'models/hd-retrained')
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--lr',type=float,default=.00065)
    p.add_argument('--seed',type=int,default=486)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
