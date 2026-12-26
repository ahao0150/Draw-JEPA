"""阶段八：相同照片与随机窗口，两个私有空间在共用特征处处理梯度冲突。"""
import argparse,copy,json,math,time
from pathlib import Path
import torch
from torch.nn import functional as F
from board import ROOT
from hd_data import BASE
from train_hd import bank_data,loss_fn
from train_joint import visual_labels,frames
from train_plan import sample,plan_loss,after_stroke
from plan_model import kernels,label_gain
from split_model import SplitJEPA,sha,PARENTS

def losses(net,ema,ref,canvas,w,step):
    b,_,side,_=ref.shape
    h=8 if step%6==0 else 4
    y=label_gain(ref,canvas,w)
    if step%3==0:
        canvas=after_stroke(ref,canvas,y,w)
        y=label_gain(ref,canvas,w)
    xy,act,future=frames(ref,canvas,h)
    pair=torch.cat([ref,canvas])
    labels=visual_labels(pair)
    with torch.autocast(device_type=ref.device.type,enabled=ref.is_cuda):
        shared=net.visual.predict(1-pair)
        # 分开反传私有分支，共享骨干只执行一次反向传播。
        trunk=shared.detach().float().requires_grad_(True)
        target,policy_start=net.policy_state(trunk,pair).chunk(2)
        scores=net.decide(ref,canvas,target,policy_start)[:,:,7:-7,7:-7]
        state=net.world_state(trunk,pair)
        aux=net.world_readout(state[:,8:]/.08).sigmoid()
        fields=net.visual.decoder(trunk)
        detail=net.readout(net.project(trunk)).sigmoid()
        with torch.no_grad():
            complete=future.reshape(b*h,side,side,3).permute(0,3,1,2)
            feature=ema.visual.predict(1-complete)
            teacher=ema.world_state(feature,complete).permute(0,2,3,1).reshape(b,h,-1,12)
    start=state[b:].permute(0,2,3,1).reshape(b,-1,12)
    # 上下文分支不更新物理羽化曲线，避免通过共享的门控污染颜色。
    gates=net.world.effect(xy[:,None],act)
    colors=start[...,:8]
    context=start[...,8:]
    color_seq=[];context_seq=[]
    for i in range(h):
        ink=net.world.ink(act[:,i,6:9]-.5).unsqueeze(1)
        colors=colors+gates[:,i]*(net.world.state.color(colors)+ink[...,:8])
        context=context+gates[:,i].detach()*(net.world.state.context(context)+ink[...,8:])
        color_seq.append(colors);context_seq.append(context)
    c=torch.stack(color_seq,1)
    ctx=torch.stack(context_seq,1)
    rgb=canvas.permute(0,2,3,1).reshape(b,-1,3)
    weight=1+10*((future-rgb[:,None]).abs().amax(-1,keepdim=True)>.004).float()
    def temporal(z,label):
        diff=z-label
        return (diff.square()*weight).mean()+1.5*diff.diff(dim=1).square().mean()
    # 颜色本身和相对变化分别监督，防止只优化末帧掩盖初始色偏。
    probe=net.world.probe.color
    rgb0=probe(start[...,:8])
    rgb_hat=probe(c)
    calibration=F.mse_loss(rgb0,rgb)+F.mse_loss(rgb_hat,future)
    motion=((rgb_hat-rgb0[:,None]-future+rgb[:,None]).square()*weight).mean()
    physical=temporal(c,teacher[...,:8])+2*calibration+2*motion
    context_loss=temporal(ctx,teacher[...,8:])+.015*F.mse_loss(aux.float(),labels[:,12:16])
    policy=plan_loss(scores.float(),y)+.02*F.mse_loss(detail.float(),labels)
    visual=loss_fn(fields,labels)
    return dict(visual=visual,policy=policy,context=context_loss,physical=physical),shared,trunk

def orthogonalize(a,b):
    a2=(a*a).sum().clamp_min(1.e-22)
    b2=(b*b).sum().clamp_min(1.e-22)
    dot=(a*b).sum()
    neg=dot.clamp_max(0)
    u=a-neg/b2*b
    v=b-neg/a2*a
    return u,v,dot/(a2*b2).sqrt(),F.cosine_similarity(u.flatten(),v.flatten(),dim=0)

def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(5)
    dev=args.device
    net=SplitJEPA(True).to(dev,memory_format=torch.channels_last).eval()
    ema=copy.deepcopy(net).requires_grad_(False)
    pairs=[(b,a) for (k,a),b in zip(net.named_parameters(),ema.parameters())
           if k.startswith(('visual.','world_project.','world.encoder.'))]
    rates=dict(visual=.000007,policy=.000025,world=.00014,project=.00023,readout=.0003,
               policy_adapter=.00038,policy_color=.00009,world_project=.0008,world_readout=.001)
    weights=dict(visual=.7,policy=1.,context=18.,physical=200.)
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=rates[k],name=k) for k,m in net.named_children()],
                          weight_decay=.0005,fused=dev=='cuda')
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda',init_scale=512)
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=dict(steps=args.steps,batch=args.batch,device=dev,seed=args.seed,weights=weights,rates=rates,
             parameters=sum(p.numel() for p in net.parameters()),parents={k:sha(ROOT/p) for k,p in PARENTS.items()},
             index=sha(BASE/'index.json'))
    print(cfg,flush=True)
    bank,native=bank_data('cpu')
    cfg.update(images=len(bank),native=native)
    w=kernels(dev)
    log=[];audit=[];conflicts=[];start=time.perf_counter()
    for i in range(1,args.steps+1):
        for group in opt.param_groups:
            group['lr']=rates[group['name']]*min(1,i/60)*(.08+.92*(.5+.5*math.cos(math.pi*i/args.steps)))
        ref,canvas=sample(bank,native,args.batch,i)
        opt.zero_grad(set_to_none=True)
        terms,shared,trunk=losses(net,ema,ref.to(dev),canvas.to(dev),w,i)
        parts={k:weights[k]*v for k,v in terms.items()}
        # 只在两条任务支路的共享入口上消除互相反向的分量。
        if i in [1,args.steps]:
            leaves=dict(shared=trunk,policy_head=net.policy.head[1].weight,policy_color=net.policy_color.skip.weight,
                        world_head=net.world_project[0].weight,color=net.world.encoder.skip.weight,
                        physics=net.world.state.color.weight,context=net.world.state.context.weight)
            norms={}
            for name,term in parts.items():
                grads=torch.autograd.grad(term,list(leaves.values()),retain_graph=True,allow_unused=True)
                norms[name]={k:float(g.norm()) if g is not None else 0. for k,g in zip(leaves,grads)}
            assert norms['policy']['world_head']==norms['policy']['color']==norms['physical']['policy_head']==0
            assert norms['context']['shared']>0 and norms['policy']['shared']>0
            audit.append(dict(step=i,gradients=norms))
            print(audit[-1],flush=True)
        p=torch.autograd.grad(scaler.scale(parts['policy']),trunk,retain_graph=True)[0]
        q=torch.autograd.grad(scaler.scale(parts['context']),trunk,retain_graph=True)[0]
        u,v,before,after=orthogonalize(p,q)
        conflicts.append(torch.stack([before,after]).detach())
        total=sum(parts.values())
        scaler.scale(total).backward()
        shared.backward((trunk.grad-p-q+u+v).to(shared.dtype))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        scaler.step(opt);scaler.update()
        with torch.no_grad():
            # 半径有界，避免状态矩阵在训练中跨过零点。
            C=net.world.state.context.weight
            origin=.6*torch.eye(4,device=dev)
            shift=C-origin
            C.copy_(origin+shift*(.18/shift.norm().clamp_min(.18)))
            torch._foreach_lerp_([b for b,a in pairs],[a for b,a in pairs],.02)
        if i==1 or i%100==0 or i==args.steps:
            cos=torch.stack(conflicts)
            row=dict(step=i,seconds=round(time.perf_counter()-start,2),loss=float(total.detach()),
                     conflicts=int((cos[:,0]<0).sum()),residual_conflicts=int((cos[:,1]<-1.e-6).sum()),
                     minimum_cosine=float(cos[:,0].min()),post_minimum=float(cos[:,1].min()),
                     **{k:float(v.detach()) for k,v in terms.items()})
            print(row,flush=True);log.append(row)
            (args.out/'training.json').write_text(json.dumps(dict(config=cfg,log=log,audit=audit),indent=2))
            if i%400==0 or i==args.steps:
                tmp=args.out/'split.tmp'
                torch.save(dict(weights=net.state_dict(),step=i,config=cfg),tmp)
                tmp.replace(args.out/'split.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=726)
    p.add_argument('--out',type=Path,default=ROOT/'models/split-retrained')
    train(p.parse_args())
