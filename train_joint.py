"""同一批次，视觉场、候选收益、动作状态转移三项损失，一次联合反传。"""
import argparse,copy,json,math,time
import torch
from torch.nn import functional as F
from board import ROOT
from hd_data import BASE
from train_hd import bank_data,loss_fn
from train_photo import targets,avg
from train_plan import sample,plan_loss,after_stroke
from plan_model import kernels,label_gain
from world_model import true_rollout
from joint_model import JointJEPA,PARENTS,sha

def visual_labels(rgb):
    y=targets(rgb)
    structure=avg((y[:,1:3]*2-1)*y[:,:1],7)/(.02+avg(y[:,:1],7))
    coherence=torch.linalg.vector_norm(structure,dim=1,keepdim=True).clamp(0,1)
    softness=(1-avg(y[:,11:12],5)).square()*(1-.7*coherence)
    return torch.cat([y,(structure+1)/2,coherence,softness],1)

def frames(ref,canvas,h):
    b,_,side,_=canvas.shape
    dev=ref.device
    def rand(*sz):return torch.rand(*sz,device=dev)
    center=10+rand(b,1,2)*(side-20)+(rand(b,h,2)-.5)*14
    major=2+rand(b,h,1)*13
    minor=.82+(major-.82)*rand(b,h,1)
    angle=rand(b,h,1)*math.tau
    axis=major*torch.cat([angle.cos(),angle.sin()],-1)
    pix=center.long()
    c=ref.permute(0,2,3,1)[torch.arange(b,device=dev)[:,None],pix[...,1],pix[...,0]]
    ink=torch.where(rand(b,h,1)<.2,rand(b,h,3),(c+.11*torch.randn_like(c)).clamp(0,1))
    act=torch.cat([center,axis,minor,.02+.82*rand(b,h,1)**2,ink],-1)
    coord=torch.arange(side,device=dev)+.5
    xy=torch.stack(torch.meshgrid(coord,coord,indexing='xy'),-1).reshape(1,-1,2).expand(b,-1,-1)
    rgb=canvas.permute(0,2,3,1).reshape(b,-1,3)
    return xy,act,true_rollout(rgb,xy,act)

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
        z,fields,aux=net.encode(pair,aux=True)
        goal,start=z.chunk(2)
        scores=net.decide(ref,canvas,goal,start)[:,:,7:-7,7:-7]
        with torch.no_grad():
            # 目标编码器只看真实的后续画布，不向滚动分支注入未来帧。
            complete=future.reshape(b*h,side,side,3).permute(0,3,1,2)
            teacher=ema.encode(complete).permute(0,2,3,1).reshape(b,h,-1,8)
    start=start.permute(0,2,3,1).reshape(b,-1,8)
    pred=net.world.rollout(start,xy,act)
    rgb=canvas.permute(0,2,3,1).reshape(b,-1,3)
    change=(future-rgb[:,None]).abs().amax(-1,keepdim=True)
    weight=1+10*(change>.004).float()
    match=((pred-teacher).square()*weight).mean()
    delta=torch.diff(pred,dim=1)-torch.diff(teacher,dim=1)
    dynamic=delta.square().mean()
    rec=F.mse_loss(net.world.probe(pred),future)
    visual=loss_fn(fields,labels)+.20*F.mse_loss(aux.float(),labels)
    policy=plan_loss(scores.float(),y)
    world=match+1.5*dynamic+.15*rec
    return dict(visual=visual,policy=policy,world=world)

def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(5)
    device=args.device
    net=JointJEPA(pretrained=True).to(device,memory_format=torch.channels_last)
    # 小批量微调保留各父模型的 BN 统计，所有在线参数均更新。
    net.eval()
    ema=copy.deepcopy(net).requires_grad_(False)
    teacher_params=[(b,a) for (key,a),b in zip(net.named_parameters(),ema.parameters())
                    if key.startswith(('visual.','project.','world.encoder.'))]
    rates={'visual':.000012,'policy':.000035,'world':.00009,'project':.0008,'readout':.001,'policy_adapter':.00085}
    weights={'visual':.75,'policy':1.,'world':25.}
    opt=torch.optim.AdamW([dict(params=module.parameters(),lr=rates[name],name=name)
                          for name,module in net.named_children()],weight_decay=.0005,fused=device=='cuda')
    scale=torch.amp.GradScaler('cuda',enabled=device=='cuda',init_scale=1024)
    cfg=dict(steps=args.steps,batch=args.batch,device=device,seed=args.seed,rates=rates,weights=weights,
             parameters=sum(p.numel() for p in net.parameters()),parents={k:sha(ROOT/p) for k,p in PARENTS.items()},
             index=sha(BASE/'index.json'))
    args.out.mkdir(exist_ok=True,parents=True)
    print(cfg,flush=True)
    # 全尺寸采样池留在主内存，避免与在用的本机画板争抢显存。
    bank,native=bank_data('cpu')
    cfg.update(images=len(bank),native=native)
    w=kernels(device)
    log=[];audit=[];clock=time.perf_counter()
    for step in range(1,args.steps+1):
        for group in opt.param_groups:
            group['lr']=rates[group['name']]*min(1,step/60)*(.08+.92*(.5+.5*math.cos(math.pi*step/args.steps)))
        ref,canvas=sample(bank,native,args.batch,step)
        opt.zero_grad(set_to_none=True)
        terms=losses(net,ema,ref.to(device),canvas.to(device),w,step)
        if step in (1,args.steps):
            named={'stage4_first':net.visual.context[1][0].weight,'stage4_deep':net.visual.refine[2].net[0][0].weight,
                   'stage5':net.policy.head[1].weight,'stage6':net.world.state.weight,'shared':net.project[0].weight}
            norms={}
            for k,term in terms.items():
                grad=torch.autograd.grad(term,list(named.values()),retain_graph=True,allow_unused=True)
                norms[k]={key:float(g.norm()) if g is not None else 0. for key,g in zip(named,grad)}
                assert norms[k]['stage4_first']>0 and norms[k]['stage4_deep']>0
            audit.append(dict(step=step,norms=norms))
            print('gradient audit',audit[-1],flush=True)
        loss=sum(weights[k]*v for k,v in terms.items())
        scale.scale(loss).backward()
        scale.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        scale.step(opt);scale.update()
        with torch.no_grad():
            torch._foreach_lerp_([b for b,a in teacher_params],[a for b,a in teacher_params],.02)
        if step==1 or step%100==0 or step==args.steps:
            row=dict(step=step,loss=float(loss.detach()),seconds=round(time.perf_counter()-clock,2),
                     **{k:float(v.detach()) for k,v in terms.items()})
            print(row,flush=True);log.append(row)
            (args.out/'training.json').write_text(json.dumps(dict(config=cfg,log=log,gradient_audit=audit),indent=2))
            if step%400==0 or step==args.steps:
                tmp=args.out/'joint.tmp'
                torch.save(dict(weights=net.state_dict(),step=step,config=cfg),tmp)
                tmp.replace(args.out/'joint.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=726)
    p.add_argument('--out',type=type(ROOT),default=ROOT/'models/joint-retrained')
    run(p.parse_args())
