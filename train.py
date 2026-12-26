import argparse, copy, json, time, random
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from board import ROOT, SIZE
from model import DrawJEPA, action_encoder

def fields(board):
    # 每 0.4 像素一处采样。闭合笔画没有可观察的端点。
    samples, widths, ends = [], [], []
    for s in board['strokes']:
        p=np.array(s['points'])
        if np.linalg.norm(p[0]-p[-1])>1:
            ends.extend([p[0],p[-1]])
        for a,b in zip(p,p[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(a-b)*2.5)))
            samples.extend(np.linspace(a,b,n+1))
            widths.extend([s['width']]*(n+1))
    grid=np.indices((SIZE,SIZE))[::-1].transpose(1,2,0)+.5
    d,idx=cKDTree(samples).query(grid,distance_upper_bound=9)
    e=cKDTree(ends).query(grid,distance_upper_bound=10)[0] if ends else np.full_like(d,np.inf)
    return np.stack([np.exp(-.5*(d/1.2)**2),np.exp(-.5*(e/1.65)**2),
                     np.asarray(widths+[0])[idx]/12*np.clip((7-d)/3,0,1)],0)

def data(device):
    base=ROOT/'data'/'train'
    rows=json.loads((base/'index.json').read_text('utf8'))
    assert len(rows)==100
    items=[]
    for row in rows:
        img=Image.open(base/(row['id']+'.png')).convert('RGB')
        x=1.-np.asarray(img).transpose(2,0,1)/255
        y=fields(json.loads((base/(row['id']+'.json')).read_text('utf8')))
        items.append(np.concatenate([x,y]).astype('float32'))
    return torch.from_numpy(np.stack(items)).to(device)

def action_loss(pred,y):
    center,end,width=(pred.float()-y).square().unbind(1)
    return ((1+8*y[:,0])*center+(1+32*y[:,1])*end+(.25+2*y[:,0])*width).mean()

def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dev=args.device
    cuda=dev.startswith('cuda')
    if not cuda: torch.set_num_threads(6)
    if args.color:
        import color_model as cm
        net,online,criterion=cm.ColorJEPA(init=True),cm.encoder(),cm.action_loss
    else:
        net,online,criterion=DrawJEPA(),action_encoder(),action_loss
    net=net.to(dev,memory_format=torch.channels_last)
    online=online.to(dev,memory_format=torch.channels_last)
    target=copy.deepcopy(online).requires_grad_(False).eval()
    params=list(net.parameters())+list(online.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=cuda)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00005)
    scaler=torch.amp.GradScaler('cuda',enabled=cuda)
    print(vars(args),sum(p.numel() for p in net.parameters()),flush=True)
    bank=cm.data(dev) if args.color else data(dev)
    b=args.batch
    t0=time.perf_counter()
    args.out.mkdir(exist_ok=True,parents=True)
    log=[]
    for i in range(1,args.steps+1):
        if args.color:
            x,y=cm.patches(bank,b,dev)
        else:
            theta=torch.rand(b,device=dev)*6.283
            scale=.375
            c,s=scale*theta.cos(),scale*theta.sin()
            tx,ty=(torch.rand(2,b,device=dev)-.5)*1.33
            mat=torch.stack([c,-s,tx,s,c,ty],1).reshape(b,2,3)
            grid=F.affine_grid(mat,(b,6,96,96),align_corners=False)
            batch=F.grid_sample(bank[torch.randint(len(bank),(b,),device=dev)],grid,align_corners=False)
            x,y=batch[:,:3],batch[:,3:]
            x=x*(torch.rand(b,1,1,1,device=dev)*.37+.82)
            x=(x+torch.randn_like(x)*.012).clamp_(0,1)
        # 随机遮住局部，目标侧保留完整笔画。
        mask=F.interpolate((torch.rand(b,1,24,24,device=dev)>.04).float(),scale_factor=4)
        x=(x*mask).contiguous(memory_format=torch.channels_last)
        y=y.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda' if cuda else 'cpu',enabled=cuda):
            z=net.predict(x)
            za=online(y)
            with torch.no_grad():
                zt=target(y)
            # 在线操作编码器和图片预测器共用解码器，重建监督约束表征坍缩。
            pred,aux=net.decoder(torch.cat([z,za],0)).chunk(2)
        spatial=1+4*F.avg_pool2d(y[:,0:1],2)
        latent=((1-F.cosine_similarity(z.float(),zt.float(),dim=1))*spatial[:,0]).mean()
        main=criterion(pred,y)
        recon=criterion(aux,y)
        loss=main+.5*recon+.12*latent
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        with torch.no_grad():
            for t,a in zip(target.state_dict().values(),online.state_dict().values()):
                if t.is_floating_point(): t.lerp_(a,.05 if i<100 else .01)
        if i==1 or i%100==0 or i==args.steps:
            row=dict(step=i,seconds=round(time.perf_counter()-t0,2),loss=float(loss.detach()),field=float(main.detach()),
                     latent=float(latent.detach()),autoencoder=float(recon.detach()))
            log.append(row)
            print(row,flush=True)
            conf={**vars(args),'out':str(args.out)}
            (args.out/'training.json').write_text(json.dumps(dict(args=conf,log=log),indent=2))
            if i%500==0 or i==args.steps:
                tmp=args.out/'net.tmp'
                torch.save(dict(weights=net.state_dict(),step=i,config=conf),tmp)
                tmp.replace(args.out/('color.pt' if args.color else 'draw.pt'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--color',action='store_true')
    p.add_argument('--steps',type=int,default=2500)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=type(ROOT),default=ROOT/'models'/'retrained')
    args=p.parse_args()
    if args.color and args.out.resolve()==(ROOT/'models').resolve():
        p.error('请为彩色模型使用单独目录，例如 models/color')
    train(args)
