"""用笔触收益而非静态结构代理训练阶段五规划器。"""
import argparse,copy,hashlib,json,math,time
import torch
from torch.nn import functional as F
from hd_data import BASE
from train_hd import bank_data
from plan_model import GainJEPA,features,label_gain,kernels,target_encoder,K,ROOT

def sample(bank,native,n,step):
    dev=bank.device
    size=48
    span=(1,1,1,2,2,3,4,6)[step%8]
    side=size*span
    ids=torch.randint(len(bank),(n,1,1),device=dev)
    ids[:n//3]=torch.randint(native,(n//3,1,1),device=dev)
    y,x=torch.randint(1025-side,(2,n,1,1),device=dev)
    axis=torch.arange(side,device=dev)
    flip=torch.where(torch.rand(n,1,1,device=dev)>.5,axis,side-1-axis)
    ref=bank[ids,y+axis[:,None],x+flip].permute(0,3,1,2).float()/255
    if span!=1:ref=F.avg_pool2d(ref,span)
    ref=(ref*(.88+.24*torch.rand(n,3,1,1,device=dev))).clamp(0,1)
    # 近似粗铺、局部完成和细描三个进度；模拟旧笔留下的色差及重叠。
    low=F.avg_pool2d(ref,2*(step%5)+5,1,step%5+2,count_include_pad=False)
    def noise(channels,dim):
        return F.interpolate(torch.randn(n,channels,dim,dim,device=dev),size=(size,size),mode='bilinear',align_corners=False)
    mix=(.55*noise(1,6)+.7).clamp(0,1)
    scale=torch.rand(n,1,1,1,device=dev)**2
    canvas=ref+mix*(low-ref)+noise(3,5)*.033*scale+noise(1,10)*.062*scale
    return ref,canvas.clamp(0,1)

@torch.no_grad()
def after_stroke(ref,canvas,gain,w):
    # 在每个训练窗口实际落下局部收益最大的笔，再对剩余收益重新标注。
    n,_,h,l=gain.shape
    top=gain.flatten(1).argmax(1)
    k=top//(h*l)
    y,x=top//l%h,top%l
    axis=torch.arange(15,device=w.device)
    sub=(torch.arange(n,device=w.device)[:,None,None],y[:,None,None]+axis[None,:,None],x[:,None,None]+axis)
    dst=canvas.permute(0,2,3,1)
    a=w[k,0,:,:,None]
    old=dst[sub]
    col=((ref.permute(0,2,3,1)[sub]-(1-a)*old)*a).sum((1,2),keepdim=True)/a.square().sum((1,2),keepdim=True)
    dst[sub]=old+a*(col.clamp(0,1)-old)
    return dst.permute(0,3,1,2)

def plan_loss(p,y):
    delta=F.smooth_l1_loss(p,y,reduction='none')
    best=y.amax(1)
    # 既回归每个收益，又学习同一位置的笔形排序和跨位置的优先级。
    fit=(delta*(.4+y.clamp_max(5))).mean()
    shape=F.kl_div(F.log_softmax(p*2,dim=1),F.softmax(y*2,dim=1),reduction='none').sum(1)
    rank=F.kl_div(F.log_softmax(p.amax(1).flatten(1)*1.6,dim=1),
                  F.softmax(best.flatten(1)*1.6,dim=1),reduction='batchmean')
    return fit+.28*(shape*best.clamp_max(2)).mean()+.16*rank

def train(args):
    torch.manual_seed(args.seed)
    dev=args.device
    cuda=dev=='cuda'
    if not cuda:torch.set_num_threads(6)
    net=GainJEPA().to(dev,memory_format=torch.channels_last)
    online=target_encoder().to(dev,memory_format=torch.channels_last)
    ema=copy.deepcopy(online).requires_grad_(False).eval()
    cfg={**vars(args),'out':str(args.out),'params':sum(p.numel() for p in net.parameters()),
         'index':hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest(),'actions':K}
    bank,native=bank_data(dev)
    cfg.update(images=len(bank),native=native)
    print(cfg,flush=True)
    w=kernels(dev)
    params=list(net.parameters())+list(online.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,fused=cuda)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda)
    src=[v for v in online.state_dict().values() if v.is_floating_point()]
    dst=[v for v in ema.state_dict().values() if v.is_floating_point()]
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter();log=[]
    for step in range(1,args.steps+1):
        lr=.000035+(args.lr-.000035)*min(step/90,1)*(.5+.5*math.cos(step*math.pi/args.steps))
        opt.param_groups[0]['lr']=lr
        ref,canvas=sample(bank,native,args.batch,step)
        y=label_gain(ref,canvas,w)
        if step%3==0:
            canvas=after_stroke(ref,canvas,y,w)
            y=label_gain(ref,canvas,w)
        x=features(ref,canvas)
        x=x*(torch.rand_like(x[:,:1])>.008)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev,enabled=cuda):
            z=net.latent(x)[:,:,7:-7,7:-7]
            t=online(y)
            with torch.no_grad():target=ema(y)
            pred,aux=net.head(torch.cat([z,t])).chunk(2)
        pred=pred.float()
        plan=plan_loss(pred,y)
        latent=(1-F.cosine_similarity(z.float(),target.float(),dim=1)).mean()
        loss=plan+.22*F.smooth_l1_loss(aux.float(),y)+.14*latent
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update()
        with torch.no_grad():torch._foreach_lerp_(dst,src,.04 if step<150 else .01)
        if step==1 or step%100==0 or step==args.steps:
            with torch.no_grad():
                actual=y.flatten(1).gather(1,pred.flatten(1).argmax(1,keepdim=True))
                ratio=(actual.expm1()/(y.flatten(1).amax(1,keepdim=True).expm1()+1e-6)).mean()
            row=dict(step=step,loss=float(loss.detach()),plan=float(plan.detach()),latent=float(latent.detach()),
                     training_gain_ratio=float(ratio),seconds=round(time.perf_counter()-start,2))
            print(row,flush=True);log.append(row)
            (args.out/'training.json').write_text(json.dumps(dict(config=cfg,log=log),indent=2))
            if step%500==0 or step==args.steps:
                tmp=args.out/'plan.tmp'
                torch.save(dict(weights=net.state_dict(),config=cfg,step=step),tmp)
                tmp.replace(args.out/'plan.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=type(ROOT),default=ROOT/'models/plan-retrained')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--seed',type=int,default=515)
    p.add_argument('--lr',type=float,default=.0018)
    train(p.parse_args())
