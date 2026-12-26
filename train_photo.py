"""阶段三照片训练。自监督生成笔触代理目标，不读取留出图像。"""
import argparse,copy,hashlib,json,math,time
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F
from board import ROOT
from photo_data import BASE
from photo_model import PhotoJEPA,teacher

def train_bank(device):
    rows=json.loads((BASE/'index.json').read_text('utf8'))
    train=[r for r in rows if r['split']=='train']
    assert len(train)>240 and not {r['sha256'] for r in train}&{r['sha256'] for r in rows if r['split']!='train'}
    images=[]
    for r in train:
        p=BASE/'cache'/(r['id']+'.png')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']: raise ValueError(p)
        images.append(np.asarray(Image.open(p).convert('RGB')))
    return torch.from_numpy(np.stack(images)).to(device),sum(r['kind']=='face' for r in train)

def avg(x,k):
    return F.avg_pool2d(x,k,stride=1,padding=k//2,count_include_pad=False)

def targets(rgb):
    # 结构张量给出沿等亮线的无向笔触方向，两个尺度的局部残差决定细节密度。
    lum=(rgb[:,0:1]*.299+rgb[:,1:2]*.587+rgb[:,2:3]*.114)
    v=F.pad(lum,(1,1,1,1),mode='replicate')
    dx=(v[:,:,1:-1,2:]-v[:,:,1:-1,:-2])*.5
    dy=(v[:,:,2:,1:-1]-v[:,:,:-2,1:-1])*.5
    a,b,c=avg(torch.cat([dx*dx,dy*dy,dx*dy],1),3).chunk(3,1)
    energy=a+b
    strength=energy.sqrt()
    cosine=(b-a)/(energy+.00035)
    sine=-2*c/(energy+.00035)
    fine=lum-avg(lum,3)
    shade=avg(lum,9)
    high=avg(fine.abs(),3)
    texture=avg((lum-shade).abs(),5)
    density=1-torch.exp(-10*strength-16*high-4*texture)
    width=torch.exp(-21*strength-18*high)
    return torch.cat([density,(cosine+1)*.5,(sine+1)*.5,width,
                      rgb,shade,.5+.5*torch.tanh(11*fine),
                      1-torch.exp(-18*high),1-torch.exp(-7*texture),
                      (strength*8).clamp(0,1)],1)

def batch(bank,nfaces,b):
    dev=bank.device
    # 优先在头像上半部分和中部取样，保留随机全幅裁块。
    idx=torch.randint(len(bank),(b,1,1),device=dev)
    row,col=torch.randint(257,(2,b,1,1),device=dev)
    focus=(idx<nfaces)&(torch.rand_like(idx,dtype=torch.float)<.7)
    row=torch.where(focus,row*3//4,row)
    col=torch.where(focus,32+col*3//4,col)
    axis=torch.arange(64,device=dev)
    horiz=torch.where(torch.rand(b,1,1,device=dev)>.5,axis,63-axis)
    img=bank[idx,row+axis[:,None],col+horiz].permute(0,3,1,2).float()/255
    gamma=.75+.55*torch.rand(b,1,1,1,device=dev)
    img=(img.pow(gamma)*(.85+.3*torch.rand(b,3,1,1,device=dev))).clamp_(0,1)
    y=targets(img)
    mask=F.interpolate((torch.rand(b,1,16,16,device=dev)>.025).float(),scale_factor=4)
    x=(1-img+torch.randn_like(img)*.003).clamp_(0,1)*mask
    return x.contiguous(memory_format=torch.channels_last),y.contiguous(memory_format=torch.channels_last)

def loss_fn(pred,y):
    d=(pred.float()-y).square()
    # 亮度及颜色保真，方向、有效笔宽和高频纹理强调。
    focus=1+1.6*y[:,0:1]+y[:,9:10]
    return ((d[:,:4].mean(1,keepdim=True)+1.4*d[:,4:8].mean(1,keepdim=True)
             +1.3*d[:,8:].mean(1,keepdim=True))*focus).mean()

def run(args):
    torch.manual_seed(args.seed)
    dev=args.device
    cuda=dev=='cuda'
    if not cuda:torch.set_num_threads(6)
    cfg={**vars(args),'out':str(args.out)}
    net=PhotoJEPA(init=True).to(dev,memory_format=torch.channels_last)
    online=teacher().to(dev,memory_format=torch.channels_last)
    ema=copy.deepcopy(online).requires_grad_(False).eval()
    cfg['parameters']=sum(p.numel() for p in net.parameters())
    cfg['parent']=hashlib.sha256((ROOT/'models/color/color.pt').read_bytes()).hexdigest()
    cfg['index']=hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest()
    bank,nfaces=train_bank(dev)
    cfg['faces']=nfaces
    cfg['fur']=len(bank)-nfaces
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
        x,y=batch(bank,nfaces,args.batch)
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
            if step%500==0 or step==args.steps:
                temp=args.out/'photo.tmp'
                torch.save(dict(weights=net.state_dict(),step=step,config=cfg),temp)
                temp.replace(args.out/'photo.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'models/photo-retrained')
    p.add_argument('--steps',type=int,default=3600)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--lr',type=float,default=.0012)
    p.add_argument('--seed',type=int,default=169)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
