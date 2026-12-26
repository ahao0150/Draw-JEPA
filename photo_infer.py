"""照片重画。带方向的自适应区域分组、线性渐变铺色和局部细笔。"""
import argparse,io
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from skimage.measure import label
from board import ROOT,dump,bake
from photo_model import PhotoJEPA
from paint import to_svg
from infer import prepare

Y,X=np.indices((256,256),dtype='float32')
XY=np.stack([X.ravel(),Y.ravel()],1)+.5
# Morton 顺序做分层取样，保持空间邻近性。
def morton(a):
    a=a.astype(np.int32)
    return sum(((a>>i)&1)<<(2*i) for i in range(8))
ORDER=np.argsort((morton(X)+2*morton(Y)).ravel())
def normalized(a,b):
    return a/np.maximum(b,1e-7)

def partition(rgb,f,count):
    density,u,v,narrow=f[:4].reshape(4,-1)
    u,v=2*u-1,2*v-1
    texture,contrast=f[9:11].reshape(2,-1)
    fine=np.abs(f[8].ravel()-.5)
    # 组合模型的笔触密度、明暗变化和高频响应，确定画笔落点。
    weight=(.045+.78*density**2+.64*texture**2+.22*contrast+.5*fine)
    cdf=weight[ORDER].cumsum(dtype=np.float64)
    idx=ORDER[np.searchsorted(cdf,(np.arange(count)+.5)*cdf[-1]/count)]
    # 模型颜色和真实局部色共同控制区域边界，薄笔沿等亮线延展。
    col=.86*rgb.reshape(-1,3)+.14*f[4:7].reshape(3,-1).T*255
    luma=col@np.array([.3,.59,.11],dtype='float32')
    features=np.column_stack([luma*.86,col*.36])
    pos=XY[idx].copy()
    colors=features[idx].copy()
    orient=np.column_stack([u,v])*.64
    spacing=np.sqrt(65536/count)
    color_scale=(spacing/(17+23*texture))**2
    w=.36+weight
    for j in range(4):
        nearest=cKDTree(pos).query(XY,k=10,workers=4)[1].astype('int32')
        dx,dy=(XY[:,None]-pos[nearest]).transpose(2,0,1)
        spatial=dx*dx+dy*dy-((dx*dx-dy*dy)*orient[:,0,None]+2*dx*dy*orient[:,1,None])
        dist=spatial*(1.4-.65*narrow[:,None])
        for k in range(4):
            dist+=color_scale[:,None]*(features[:,k,None]-colors[nearest,k])**2
        ids=nearest[np.arange(len(XY)),dist.argmin(1)]
        if j<3:
            def total(a):return np.bincount(ids,a,minlength=count)
            denom=total(w)
            for values,centers in [(features,colors),(XY,pos)]:
                for k in range(centers.shape[1]):
                    centers[:,k]=np.where(denom>0,normalized(total(w*values[:,k]),denom),centers[:,k])
    # 合并离散小岛。每个铺色路径都必须连通。
    tags=ids.reshape(256,256)
    comp=label(tags+1,connectivity=1)
    area=np.bincount(comp.ravel())
    largest=np.zeros(count,int)
    np.maximum.at(largest,ids,area[comp.ravel()])
    good=area[comp]==largest[tags]
    if not good.all():
        best=np.full(tags.shape,np.inf)
        yy,xx=np.where(~good)
        near=ndi.distance_transform_edt(~good,return_indices=True,return_distances=False)
        owner=tags[tuple(near[:,yy,xx])]
        for dy,dx in [(0,1),(0,-1),(-1,0),(1,0)]:
            a,b=(yy+dy).clip(0,255),(xx+dx).clip(0,255)
            cost=np.abs(rgb[yy,xx]-rgb[a,b]).sum(1)
            ok=good[a,b]&(cost<best[yy,xx])
            best[yy[ok],xx[ok]]=cost[ok]
            owner[ok]=tags[a[ok],b[ok]]
        tags[yy,xx]=owner
    return tags

def contours(tags,count):
    # 共用像素边界，避免独立抗锯齿时露底。顺时针外轮廓，去除共线点。
    padded=np.pad(tags,1,constant_values=-1)
    links=[{} for _ in range(count)]
    for dy,dx,start,end in [(-1,0,0,1),(0,1,1,258),(1,0,258,257),(0,-1,257,0)]:
        y,x=np.where(tags!=padded[1+dy:257+dy,1+dx:257+dx])
        corners=(y*257+x)
        for k,p,q in zip(tags[y,x].tolist(),(corners+start).tolist(),(corners+end).tolist()):
            links[k][p]=q
    for i,edges in enumerate(links):
        best=[];maxarea=0
        while edges:
            p=next(iter(edges));start=p;pts=[];area=0
            while p in edges:
                q=edges.pop(p)
                x,y=p%257,p//257
                area+=x*(q//257)-y*(q%257)
                pts.append((x,y))
                p=q
            if p!=start and len(pts)<3:continue
            if abs(area)>maxarea:best,maxarea=pts,abs(area)
        if len(best)<3:continue
        poly=[]
        for j,(x,y) in enumerate(best):
            ax,ay=best[j-1];bx,by=best[(j+1)%len(best)]
            if (x==ax==bx) or (y==ay==by):continue
            poly.append([x,y])
        if len(poly)>=3:yield maxarea,i,poly

def colors_hex(values):
    return ['#%02x%02x%02x'%tuple(c) for c in np.rint(values).clip(0,255).astype('uint8').tolist()]

def paint_regions(rgb,f,tags,count):
    # 各区域共用向量化最小二乘，拟合主明暗方向和两个色标。
    idx=tags.ravel()
    total=lambda a:np.bincount(idx,a,minlength=count)
    size=total(None)
    mean=lambda a:total(a)/np.maximum(size,1)
    px,py=XY.T
    cx,cy=mean(px),mean(py)
    x,y=px-cx[idx],py-cy[idx]
    col=rgb.reshape(-1,3)
    center=np.stack([mean(ch) for ch in col.T],1)
    diff=col-center[idx]
    xx,xy,yy=total(x*x)+.2,total(x*y),total(y*y)+.2
    det=xx*yy-xy**2
    dx=np.stack([total(x*c) for c in diff.T],1)
    dy=np.stack([total(y*c) for c in diff.T],1)
    sx=(dx*yy[:,None]-dy*xy[:,None])/det[:,None]
    sy=(dy*xx[:,None]-dx*xy[:,None])/det[:,None]
    phi=.5*np.arctan2(2*(sx*sy).sum(1),(sx*sx-sy*sy).sum(1))
    a,b=np.cos(phi),np.sin(phi)
    t=x*a[idx]+y*b[idx]
    lo,hi=np.zeros(count),np.zeros(count)
    np.minimum.at(lo,idx,t);np.maximum.at(hi,idx,t)
    slope=np.stack([total(t*c) for c in diff.T],1)/(total(t*t)[:,None]+.08)
    one,two=center+lo[:,None]*slope,center+hi[:,None]*slope
    change=np.max(abs(one-two),axis=1)
    axes=np.stack([cx+lo*a,cy+lo*b,cx+hi*a,cy+hi*b],1).round(2).tolist()
    c0,c1,c2=map(colors_hex,[center,one,two])
    # 先铺整张底色，再从大色块到小色块填充。
    result=[dict(tool='fill',color=colors_hex(col.mean(0,keepdims=True))[0],width=1,points=[[0,0],[256,0],[256,256],[0,256]])]
    for area,i,pts in sorted(contours(tags,count),reverse=True):
        op=dict(tool='fill',color=c0[i],points=pts,width=1)
        if change[i]>3.5 and size[i]>=3:
            op.update(tool='linear',axis=axes[i],color=c1[i],color2=c2[i])
        result.append(op)
    return result

def render(strokes):
    return np.asarray(Image.open(io.BytesIO(bake(to_svg({'strokes':strokes})))).convert('RGB'),dtype='float32')

def retouch(rgb,fields,ops,budget):
    """细笔阶段。沿预测切线试笔，局部最小二乘求颜色并用预计误差下降排优先级。"""
    canvas=render(ops)
    ly,lx=np.indices((5,5)).reshape(2,-1)-2
    for iteration in range(3):
        remaining=budget-len(ops)
        if remaining<=0:break
        error=((rgb-canvas)**2).mean(2)
        priority=error*(.7+fields[0]+fields[9])
        samples=min(6500,remaining*6+500)
        potential=np.argpartition(-priority.ravel(),samples)[:samples]
        y,x=np.unravel_index(potential,error.shape)
        angle=.5*np.arctan2(2*fields[2,y,x]-1,2*fields[1,y,x]-1)
        ux,uy=np.cos(angle),np.sin(angle)
        width=.84+.75*fields[3,y,x]
        iy=(y[:,None]+ly).clip(0,255)
        ix=(x[:,None]+lx).clip(0,255)
        actual=rgb[iy,ix]
        current=canvas[iy,ix]
        best=np.full(len(y),-1.)
        best_width=width.copy()
        colors=np.zeros((len(y),3))
        extent=np.zeros(len(y))
        for length,diam in [(0,1.12),(.66,width),(1.42,width)]:
            t=np.clip(lx*ux[:,None]+ly*uy[:,None],-length,length)
            dist=np.hypot(lx-ux[:,None]*t,ly-uy[:,None]*t)
            w=np.broadcast_to(diam,width.shape)
            alpha=np.clip(.5+w[:,None]*.5-dist,0,1)[:,:,None]
            if length==0:alpha[:,12]=.91
            target=(actual-(1-alpha)*current)
            color=((target*alpha).sum(1)/(alpha**2).sum(1)).clip(0,255)
            new_error=target-alpha*color[:,None]
            gain=((actual-current)**2-new_error**2).sum((1,2))
            use=gain>best
            best[use],extent[use],best_width[use],colors[use]=gain[use],length,w[use],color[use]
        # 本轮避免重复覆盖，下一轮根据更新后的画面重新估计误差。
        wanted=(remaining+2-iteration)//(3-iteration)
        occupied=np.zeros((256,256),bool)
        indices=[]
        for k in np.argsort(-(best*(.8+fields[0,y,x]))):
            if occupied[y[k],x[k]] or best[k]<12:continue
            a,b=y[k],x[k]
            radius=1+int(extent[k]>1)
            occupied[max(0,a-radius):a+radius+1,max(0,b-radius):b+radius+1]=True
            indices.append(k)
            if len(indices)>=wanted:break
        if not indices:break
        for k,col in zip(indices,colors_hex(colors[indices])):
            a,b=x[k]+.5,y[k]+.5
            dx,dy=ux[k]*extent[k],uy[k]*extent[k]
            pts=[[round(a-dx,2),round(b-dy,2)],[round(a+dx,2),round(b+dy,2)]]
            ops.append(dict(tool='pen',color=col,width=round(float(best_width[k]),2),points=pts))
        if iteration<2:
            # 只栅格化新增笔触，再合成到工作画布上。
            from resvg_py import svg_to_bytes
            svg=to_svg({'strokes':ops[-len(indices):]})
            rgba=np.asarray(Image.open(io.BytesIO(svg_to_bytes(svg_string=svg,skip_system_fonts=True))).convert('RGBA'),dtype='float32')
            canvas+=rgba[:,:,3:4]/255*(rgba[:,:,:3]-canvas)

def compose(rgb,fields,budget):
    count=int(budget*.78)
    tags=partition(rgb,fields,count)
    ops=paint_regions(rgb,fields,tags,count)
    retouch(rgb,fields,ops,budget)
    return dict(format='draw-jepa/2',size=256,engine='photo',strokes=ops)

class PhotoPainter:
    def __init__(self,path=ROOT/'models/photo/photo.pt'):
        torch.set_num_threads(4)
        self.net=PhotoJEPA()
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.net.load_state_dict(state['weights'])
        self.step=state['step']
        self.net.eval()

    @torch.inference_mode()
    def fields(self,rgb):
        x=torch.from_numpy(1-rgb.astype('float32')/255).permute(2,0,1)[None]
        return self.net(x)[0].numpy()

    def predict(self,source,budget=5200):
        rgb=prepare(source).astype('float32')
        return compose(rgb,self.fields(rgb),budget)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--out',type=Path,default=Path('portrait'))
    p.add_argument('--budget',type=int,default=5200,choices=range(300,8001),metavar='300..8000')
    p.add_argument('--model',type=Path,default=ROOT/'models/photo/photo.pt')
    args=p.parse_args()
    doc=PhotoPainter(args.model).predict(args.image,args.budget)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    svg=to_svg(doc)
    args.out.with_suffix('.svg').write_text(svg,'utf8')
    args.out.with_suffix('.png').write_bytes(bake(svg))
    print(len(doc['strokes']),'operations')
