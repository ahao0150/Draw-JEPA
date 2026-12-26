"""第五阶段：在目标图和当前画布上反复规划。在同一 1024 坐标系上执行所有笔。"""
import argparse, math
import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from board import ROOT,dump
from hd_cases import render
from hd_infer import prepare_hd,colors_hex,to_svg
from hd_brush import solve,footprints,N
from plan_model import BRUSHES,GainJEPA,features
from plan_refine import refine
from pathlib import Path

@njit(cache=True)
def select_batch(order,actions,bank,side,count,strength):
    blocked=np.zeros((side,side),np.uint8)
    indices=np.empty(count,np.int64)
    n=0
    for p in order:
        y,x=p//side,p%side
        if blocked[y,x]:continue
        indices[n]=p
        n+=1
        if n==count:break
        # 椭圆抑制：同一批优先保留不会互相覆盖的高收益笔。
        a,b,core,t=bank[actions[y,x]]
        co,si=math.cos(t),math.sin(t)
        for j in range(max(0,y-8),min(side,y+9)):
            for i in range(max(0,x-8),min(side,x+9)):
                u=(co*(i-x)+si*(j-y))/a
                v=(co*(j-y)-si*(i-x))/b
                if u*u+v*v<=strength*strength:blocked[j,i]=1
    return indices[:n]

BANK=np.array(BRUSHES,dtype=np.float32)
def placement(score,actions,count):
    side=len(score)
    order=np.argsort(-score.ravel())
    for strength in [1.04,.75,.52,.3,0.]:
        pick=select_batch(order,actions,BANK,side,count,strength)
        if len(pick)==count:break
    y,x=pick//side,pick%side
    a,b,core,t=BANK[actions[y,x]].T
    scale=N/side
    return np.stack([(x+.5)*scale,(y+.5)*scale,a*np.cos(t)*scale,a*np.sin(t)*scale,
                     np.maximum(.82,b*scale),core],1).round(2).astype('float32')

def format_doc(bg,shapes,cols):
    ops=[dict(tool='fill',color=colors_hex(bg[None])[0],width=1,points=[[0,0],[N,0],[N,N],[0,N]])]
    for (x,y,a,b,r,core),color in zip(shapes.tolist(),colors_hex(cols)):
        x,y=round(x,2),round(y,2)
        ops.append(dict(tool='air',points=[[x,y],[round(x+a,2),round(y+b,2)]],
                        width=round(2*r,2),color=color,core=round(core,2)))
    return dict(format='draw-jepa/3',engine='plan',size=N,strokes=ops)

class PlanPainter:
    def __init__(self,path=ROOT/'models/plan/plan.pt',device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(5)
        if path is None:
            self.net=None
            return
        self.net=GainJEPA()
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.step=state['step']
        self.net.load_state_dict(state['weights'])
        self.net.to(self.device,memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def proposal(self,ref,canvas,side,count,ablation):
        resized=F.interpolate(torch.from_numpy(np.stack([ref,canvas])).to(self.device).permute(0,3,1,2)/255,
                              size=(side,side),mode='bilinear',align_corners=False,antialias=True)
        target,paint=resized[:1],resized[1:]
        delta=(target-paint).square().mean(1,keepdim=True)
        energy=F.avg_pool2d(delta,13,1,6,count_include_pad=False)[0,0]
        if not ablation:
            x=features(F.pad(target,(10,)*4,mode='replicate'),F.pad(paint,(10,)*4,mode='replicate'))
            # 稠密打分，每个候选中心比较 31 种笔形。
            out=self.net(x)[0,:,10:-10,10:-10]
            gain,action=out.max(0)
            value=gain.clamp(0,14).expm1()
        else:
            # 无收益网络时使用局部结构张量与残差能量，后面的笔数、求色和几何优化相同。
            lum=target.mean(1,keepdim=True)
            dy,dx=torch.gradient(lum,dim=(2,3))
            moment=F.avg_pool2d(torch.cat([dy*dy-dx*dx,-2*dx*dy,dx*dx+dy*dy],1),5,1,2)[0]
            theta=torch.atan2(moment[1],moment[0])*.5
            action=torch.where(torch.hypot(moment[0],moment[1])>.55*moment[2],
                               3+torch.round(theta*8/math.pi).long()%8,torch.ones_like(theta,dtype=torch.long))
            value=F.avg_pool2d(target-paint,3,1,1).square().mean(1)[0]+.1*delta[0,0]
        score=value/(energy+.00042).pow(.6)
        return placement(score.cpu().numpy(),action.cpu().numpy(),count)

    def plan(self,rgb,budget,ablation=False,iterations=4):
        if not 2500<=budget<=42000:raise ValueError('笔数范围 2500 到 42000')
        assert rgb.shape==(1024,1024,3)
        ref=np.ascontiguousarray(rgb,dtype='float32')
        bg=np.rint(ref.mean((0,1)))
        initial=np.full_like(ref,bg)
        canvas=initial.copy()
        pitch=48 if budget<8500 else 34
        y,x=np.mgrid[0:N+pitch:pitch,0:N+pitch:pitch]
        x=np.clip(x+(y//pitch%2)*pitch/2-pitch/4,0,N-1)
        y=y.clip(0,N-1)
        base=np.column_stack((x.ravel()+.5,y.ravel()+.5,np.tile([1.85*pitch,0,1.85*pitch,.04],(x.size,1)))).astype('float32')
        parts=[]
        colors=[]
        def layer(shape):
            col=ref[shape[:,1].astype(int).clip(0,N-1),shape[:,0].astype(int).clip(0,N-1)].copy()
            solve(ref.reshape(-1,3),canvas.reshape(-1,3),col,*footprints(shape),3)
            parts.append(shape)
            colors.append(col)
        layer(base)
        remain=budget-1-len(base)
        factor=(budget/5200)**.34
        schedule=[(96,.04),(136,.065),(192,.095),(256,.12),(352,.14),(480,.15),(640,.15),(864,.13),(1024,.11)]
        cumulative=0
        for side,fraction in schedule:
            cumulative+=fraction
            n=round(remain*cumulative)-(sum(map(len,parts))-len(base))
            side=min(1024,round(side*factor/8)*8)
            layer(self.proposal(ref,canvas,side,n,ablation))
        shapes=np.concatenate(parts)
        cols=np.concatenate(colors)
        assert len(shapes)==budget-1
        canvas=refine(ref,initial,shapes,cols,len(base),iterations)
        return bg,shapes,cols,canvas

    def compose(self,rgb,budget,ablation=False):
        return format_doc(*self.plan(rgb,budget,ablation)[:3])

    def predict(self,source,budget=5200):
        return self.compose(prepare_hd(source),budget)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--budget',type=int,default=5200)
    p.add_argument('--model',type=Path,default=ROOT/'models/plan/plan.pt')
    p.add_argument('--out',type=Path,default=Path('plan-drawing'))
    args=p.parse_args()
    doc=PlanPainter(args.model).predict(args.image,args.budget)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dump(args.out.with_suffix('.json'),doc)
    args.out.with_suffix('.svg').write_text(to_svg(doc),'utf8')
    args.out.with_suffix('.png').write_bytes(render(doc))
    print(len(doc['strokes']),'operations')
