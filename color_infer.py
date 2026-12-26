"""彩色重画。模型预测笔触边界和材质，再拟合矢量画笔参数。"""
import io
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import find_contours, approximate_polygon
from skimage.segmentation import slic
from PIL import Image
from board import ROOT, dump, bake
from color_model import ColorJEPA
from infer import prepare
from paint import to_svg

def hexcolor(rgb):
    return '#%02x%02x%02x'%tuple(np.rint(rgb).clip(0,255).astype(int))

def regions(rgb,fields,limit):
    # 判断每个像素与右、下邻居是否属于同个笔触。小区域稍后由细节笔补绘。
    ids=np.arange(256**2).reshape(256,256)
    starts,ends=[],[]
    for k,axis in enumerate([1,0]):
        diff=np.abs(rgb-np.roll(rgb,-1,axis=axis)).max(2)
        cost=fields[k]+.009*diff
        # 沿轮廓连接局部弱边界，避免两个接触区域从单个像素连通。
        nearby=ndi.maximum_filter1d(cost,5,axis=1-axis)
        keep=(.76*cost+.24*nearby)<.20
        if axis: keep[:,-1]=False
        else: keep[-1]=False
        starts.append(ids[keep])
        ends.append(ids[keep]+(1 if axis else 256))
    u,v=np.concatenate(starts),np.concatenate(ends)
    graph=coo_matrix((np.ones(len(u),dtype='uint8'),(u,v)),shape=(ids.size,ids.size))
    n,labels=connected_components(graph,directed=False)
    sizes=np.bincount(labels)
    best=np.argsort(-sizes)[:limit]
    best=best[sizes[best]>=5]
    # 对噪声、照片等密集纹理，用预测的颜色表征和边界引导超像素分组。
    if sizes[best].sum()<.72*ids.size:
        feature=np.dstack([rgb/255*.8+.2*fields[4:7].transpose(1,2,0),fields[:2].max(0)*.15])
        return slic(feature,n_segments=limit*4,compactness=.14,convert2lab=False,start_label=1,
                    min_size_factor=.28,max_size_factor=2)
    remap=np.zeros(n,dtype=int)
    remap[best]=np.arange(1,len(best)+1)
    seeds=remap[labels].reshape(256,256)
    # 对大色块切断极窄的连接，再依据最近的内部标记归属边缘。
    extra=len(best)
    for i in range(1,min(18,len(best))+1):
        if sizes[best[i-1]]<450:break
        inside=seeds==i
        core=ndi.binary_erosion(inside,iterations=3)
        groups,num=ndi.label(core)
        if num<=1:continue
        keep=np.flatnonzero(np.bincount(groups.ravel())[1:]>60)+1
        if len(keep)<2:continue
        mapping=np.zeros(num+1,int)
        mapping[keep[0]]=i
        mapping[keep[1:]]=extra+np.arange(1,len(keep))
        extra+=len(keep)-1
        fixed=mapping[groups]
        near=ndi.distance_transform_edt(fixed==0,return_distances=False,return_indices=True)
        seeds[inside]=fixed[tuple(near[:,inside])]
    missing=seeds==0
    if missing.any():
        near=ndi.distance_transform_edt(missing,return_distances=False,return_indices=True)
        y,x=np.where(missing)
        yy,xx=near[:,y,x]
        cost=np.full(len(x),np.inf)
        for j in [-2,-1,0,1,2]:
            for i in [-2,-1,0,1,2]:
                a,b=(y+j).clip(0,255),(x+i).clip(0,255)
                val=np.abs(rgb[a,b]-rgb[y,x]).mean(1)+2*(i*i+j*j)
                ok=(val<cost)&(seeds[a,b]>0)
                yy[ok],xx[ok],cost[ok]=a[ok],b[ok],val[ok]
        seeds[y,x]=seeds[yy,xx]
    return seeds

def fit(xy,cols,rad,gradient):
    # 以主色变化方向拟合线性渐变。对径向光斑用距离场最小二乘恢复光心。
    mean=cols.mean(0)
    base=dict(tool='fill',color=hexcolor(mean),width=1)
    if len(cols)<10 or np.std(cols,axis=0).max()<2.0: return base
    center=xy.mean(0)
    q=xy-center
    z=cols-mean
    slope=np.linalg.lstsq(q,z,rcond=None)[0]
    direction=np.linalg.svd(slope,full_matrices=False)[0][:,0]
    t=q@direction
    def solve(t,a,b):
        if b-a<.3:return 1e9,mean,mean
        p=((t-a)/(b-a)).clip(0,1)
        design=np.stack([1-p,p],axis=1)
        c=np.linalg.lstsq(design,cols,rcond=None)[0].clip(0,255)
        return ((design@c-cols)**2).mean(),*c
    left,right=np.percentile(t,[.3,99.7])
    err,lo,hi=solve(t,left,right)
    if len(t)>180 and err>1:
        # 大色块的渐变轴可能比外接框短，允许两端出现纯色平台。
        for portion in (.16,.07,.03):
            delta=(right-left)*portion
            for l,r in [(left+delta,right),(left,right-delta),(left-delta,right),(left,right+delta)]:
                score,col1,col2=solve(t,l,r)
                if score<err:
                    left,right,err,lo,hi=l,r,score,col1,col2
    cost0=(z**2).mean()
    if err<cost0*.92 and np.abs(hi-lo).max()>(4 if gradient>.4 else 9):
        ax=center+np.array([left,right])[:,None]*direction
        base.update(tool='linear',color=hexcolor(lo),color2=hexcolor(hi),axis=ax.round(2).flatten().tolist())
    if len(cols)>=55 and err>1.8 and (rad>.1 or err>.06*cost0) and (len(cols)>=160 or err<160):
        # 距离与颜色投影成正比，平方后可线性求得圆心初值。
        val=z@np.linalg.svd(z,full_matrices=False)[2][0]
        A=np.column_stack([2*q,val**2,val,np.ones(len(q))])
        init=np.linalg.lstsq(A,(q*q).sum(1),rcond=None)[0][:2]
        radius=max(np.ptp(q,axis=0))
        if np.linalg.norm(init)>radius*1.6:return base
        best=1e12
        origin=init
        for step in [0,.12,.045,.016]:
            ref=origin
            for off in ([(0,0)] if not step else [(0,1),(0,-1),(1,0),(-1,0)]):
                candidate=ref+np.array(off)*radius*step
                dist=np.linalg.norm(q-candidate,axis=1)
                R=np.percentile(dist,98)
                dist=np.minimum(dist,R)
                mat=np.stack([1-dist/R,dist/R],axis=1)
                colors=np.linalg.lstsq(mat,cols,rcond=None)[0].clip(0,255)
                loss=np.square(mat@colors-cols).mean()
                if loss<best: best,origin,pair,span=loss,candidate,colors,R
        if best<err*(.92 if rad>.25 else .72):
            x,y=center+origin
            base.update(tool='radial',color=hexcolor(pair[0]),color2=hexcolor(pair[1]),
                        axis=np.round([x,y,x+span,y],2).tolist())
    return base

def trace(mask,offset):
    loops=find_contours(np.pad(mask.astype(float),1),.5,fully_connected='high')
    if not loops:return []
    line=max(loops,key=len)
    if len(line)>10:line=ndi.gaussian_filter1d(line,.64,axis=0,mode='wrap')
    pts=approximate_polygon(line,.36)[:-1,::-1]+offset-.5
    return np.round(pts,2).tolist()

def layers(rgb,fields,limit=340):
    labels=regions(rgb,fields,limit)
    sizes=np.bincount(labels.ravel())
    boxes=ndi.find_objects(labels)
    ranks=np.zeros(len(sizes),int)
    coverage=sizes.copy()
    for j,box in enumerate(boxes,1):
        if sizes[j]>20:coverage[j]=ndi.binary_fill_holes(labels[box]==j).sum()
    order=np.argsort(-coverage[1:])+1
    ranks[order]=np.arange(len(order))
    rankmap=ranks[labels]
    result=[]
    for rank,i in enumerate(order):
        if not sizes[i]:continue
        sy,sx=boxes[i-1]
        y0,x0=sy.start,sx.start
        mask=labels[sy,sx]==i
        inside=ndi.binary_erosion(mask) if sizes[i]>36 else mask
        if inside.sum()<.33*sizes[i]:inside=mask
        y,x=np.where(inside)
        step=max(1,len(x)//1800)
        x,y=x[::step]+x0,y[::step]+y0
        op=fit(np.stack([x+.5,y+.5],axis=1),rgb[y,x],fields[2,y,x].mean(),fields[3,y,x].mean())
        if rank==0 and sizes[i]>4000:
            pts=[[0,0],[256,0],[256,256],[0,256]]
        else:
            # 后绘制的小块允许压住下层边缘，避免相邻抗锯齿边界漏白。
            y0,x0=max(0,y0-1),max(0,x0-1)
            sl=np.s_[y0:sy.stop+1,x0:sx.stop+1]
            region=rankmap[sl]
            ink=region==rank
            mask=ink|(ndi.binary_dilation(ink)&(region>rank))
            pts=trace(mask,np.array([x0,y0]))
        if len(pts)>=3:
            op['points']=pts
            result.append(op)
    if sizes[order[0]]<=4000:
        result.insert(0,dict(tool='fill',width=1,color=hexcolor(rgb.mean((0,1))),points=[[0,0],[256,0],[256,256],[0,256]]))
    return result

def details(rgb,fields,strokes,limit=170):
    """大面积铺色后，结合预测细线概率和残差补上星光、反射等细节。"""
    preview=np.asarray(Image.open(io.BytesIO(bake(to_svg({'strokes':strokes})))).convert('RGB'))
    err=np.max(np.abs(rgb-preview),axis=2)
    mask=err>(25-11*fields[7])
    labels,n=ndi.label(mask,np.ones((3,3)))
    counts=np.bincount(labels.ravel())
    energy=np.bincount(labels.ravel(),weights=err.ravel()**2)
    boxes=ndi.find_objects(labels)
    additions=[]
    for j in np.argsort(-energy[1:])+1:
        if len(additions)>=limit:break
        sy,sx=boxes[j-1]
        if energy[j]<3300:continue
        local=labels[sy,sx]==j
        y,x=np.where(local)
        x,y=x+sx.start,y+sy.start
        cols=rgb[y,x]
        xy=np.column_stack([x+.5,y+.5])
        if counts[j]<=9 and max(np.ptp(x),np.ptp(y))<=4:
            weights=err[y,x]
            xy0=np.average(xy,axis=0,weights=weights)
            color=cols[np.argmax(weights)]
            w=np.clip((weights.sum()/weights.max())**.5*1.13,.9,3.2)
            additions.append(dict(tool='pen',color=hexcolor(color),width=round(float(w),2),points=[xy0.round(2).tolist()]*2))
        elif len(x)>7:
            direction=np.linalg.svd(xy-xy.mean(0),full_matrices=False)[2][0]
            t=(xy-xy.mean(0))@direction
            cross=np.std((xy-xy.mean(0))@[-direction[1],direction[0]])
            if cross<1.1 and np.ptp(t)>8 and np.ptp(t)>cross*10:
                pts=xy.mean(0)+np.array([min(t),max(t)])[:,None]*direction
                a,b=np.median(cols[t<=np.median(t)],0),np.median(cols[t>=np.median(t)],0)
                w=np.clip(len(x)/(np.ptp(t)+1),.8,3)
                pen=dict(tool='pen',color=hexcolor((a+b)/2),width=round(float(w),2),points=pts.round(2).tolist())
                if np.abs(a-b).max()>9:
                    pen.update(tool='gradient',color=hexcolor(a),color2=hexcolor(b))
                additions.append(pen)
            elif len(x)>7 and np.std(cols,axis=0).mean()<48:
                pts=trace(local,np.array([sx.start,sy.start]))
                if len(pts)<3 or ndi.binary_fill_holes(local).sum()>1.15*len(x):continue
                op=fit(xy,cols,fields[2,y,x].mean(),fields[3,y,x].mean())
                op['points']=pts
                additions.append(op)
    return additions

class ColorPainter:
    def __init__(self,path=ROOT/'models/color/color.pt'):
        torch.set_num_threads(4)
        self.net=ColorJEPA()
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.net.load_state_dict(state['weights'])
        self.net.eval()
        self.step=state['step']

    @torch.inference_mode()
    def fields(self,rgb):
        x=torch.from_numpy(1-rgb.astype('float32')/255).permute(2,0,1)[None]
        return self.net(x)[0].numpy()

    def predict(self,source):
        rgb=prepare(source)
        fields=self.fields(rgb)
        strokes=layers(rgb.astype('float32'),fields)
        strokes.extend(details(rgb.astype('float32'),fields,strokes))
        return dict(format='draw-jepa/2',size=256,strokes=strokes)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--out',type=Path,default=Path('painting'))
    p.add_argument('--model',type=Path,default=ROOT/'models/color/color.pt')
    args=p.parse_args()
    doc=ColorPainter(args.model).predict(args.image)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    svg=to_svg(doc)
    args.out.with_suffix('.svg').write_text(svg,'utf8')
    args.out.with_suffix('.png').write_bytes(bake(svg))
    print(len(doc['strokes']),'operations')
