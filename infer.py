"""单图推理。无标签、无模板检索。"""
import argparse, io
from pathlib import Path
from skimage.measure import approximate_polygon
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.morphology import skeletonize
from scipy.ndimage import gaussian_filter1d
from board import ROOT, SIZE, pen, make_board, dump, to_svg, bake
from model import DrawJEPA

def prepare(source):
    with Image.open(source) as im:
        if im.width*im.height > 20000000:
            raise ValueError('图片超过 2000 万像素')
        im=ImageOps.exif_transpose(im).convert('RGBA')
        im=ImageOps.contain(im,(SIZE,SIZE),Image.Resampling.LANCZOS)
        bg=Image.new('RGB',(SIZE,SIZE),'white')
        bg.paste(im,((SIZE-im.width)//2,(SIZE-im.height)//2),im)
        return np.asarray(bg)

def graph_chains(mask):
    """提取分叉之间的边，合并相邻的分叉像素，保留独立闭环。"""
    pixels=set(zip(*np.nonzero(skeletonize(mask))))
    nearby={p: sorted((p[0]+j,p[1]+i) for j in (-1,0,1) for i in (-1,0,1)
                      if (j or i) and (p[0]+j,p[1]+i) in pixels) for p in pixels}
    junctions={p for p in pixels if len(nearby[p])>2}
    node={p:p for p in pixels if len(nearby[p])<2}
    for p in sorted(junctions):
        if p in node: continue
        stack=[p]
        cluster={p}
        while stack:
            for n in nearby[stack.pop()]:
                if n in junctions and n not in cluster:
                    cluster.add(n)
                    stack.append(n)
        center=tuple(np.mean(sorted(cluster),axis=0))
        for n in cluster: node[n]=center
    seen=set()
    paths=[]
    for p in sorted(node)+sorted(pixels-set(node)):
        for n in nearby[p]:
            if (p,n) in seen or (p in node and n in node and node[n]==node[p]): continue
            line=[node.get(p,p)]
            a,b=p,n
            while True:
                seen.update(((a,b),(b,a)))
                line.append(node.get(b,b))
                if b in node or b==p: break
                c,d=nearby[b]
                a,b=b,(c if c!=a else d)
            if len(line)>=4:
                paths.append(np.array(line,dtype=float))
    return paths

def sample(arr,pts):
    y,x=np.clip(np.rint(pts).astype(int),0,SIZE-1).T
    return arr[y,x]

def link(paths,img):
    # 在每个交点，优先延续相同墨色、切线连续的两段。
    joints={}
    for i,p in enumerate(paths):
        for side,q in enumerate((p,p[::-1])):
            d=q[min(8,len(q)-1)]-q[0]
            direction=d/max(np.linalg.norm(d),.01)
            color=np.median(sample(img,q[min(4,len(q)-1):13]),axis=0)
            joints.setdefault(tuple(q[0]),[]).append((i*2+side,direction,color))
    pairs={}
    for pt,arms in joints.items():
        scores=[]
        for k,(i,d,col) in enumerate(arms):
            for j,v,rgb in arms[k+1:]:
                diff=np.linalg.norm(col-rgb)
                score=d@v+min(diff/75,2.4)
                if (i//2==j//2 or diff<85) and (len(arms)>2 or score<.72):
                    scores.append((score,i,j))
        for score,i,j in sorted(scores):
            if i in pairs or j in pairs: continue
            pairs[i],pairs[j]=j,i
    used=set()
    merged=[]
    for start in sorted(range(len(paths)*2),key=lambda i:i in pairs):
        if start//2 in used: continue
        seq=[]
        i=start
        while i//2 not in used:
            used.add(i//2)
            p=paths[i//2][::1 if i%2==0 else -1]
            seq.extend(p[1:] if seq else p)
            if (i^1) not in pairs: break
            i=pairs[i^1]
        p=np.array(seq)
        if len(p)>4: merged.append(p)
    return merged

def refine(p,center,end):
    # 用预测场的局部重心恢复亚像素位置，端点单独校准。
    loop=np.array_equal(p[0],p[-1])
    patch=np.indices((7,7)).reshape(2,-1).T-3
    def adjust(q,field):
        ij=np.clip(q.round().astype(int)[:,None,:]+patch,0,SIZE-1)
        mass=field[ij[:,:,0],ij[:,:,1]]**2
        return (mass[:,:,None]*ij).sum(1)/np.maximum(mass.sum(1,keepdims=True),1e-6)
    out=adjust(p,center)
    out=gaussian_filter1d(out,.8,axis=0,mode='nearest')
    if loop:
        out[0]=out[-1]=(out[0]+out[-1])/2
    else:
        for i in [0,-1]:
            loc=adjust(p[[i]],end)[0]
            if np.linalg.norm(loc-p[i])<4 and sample(end,[loc])[0]>.22:
                out[i]=loc
            else: out[i]=p[i]
    return out

def decode(rgb,fields):
    center,end,width=fields
    mask=center>.34
    if mask.mean()>.28:
        raise ValueError('线条过密，请使用浅底、轮廓清楚的线稿')
    paths=link(graph_chains(mask),rgb)
    strokes=[]
    for p in paths:
        q=refine(p,center,end)
        if len(q)<6 or np.max(np.ptp(q,axis=0))<3: continue
        color=np.median(sample(rgb,q),axis=0).round().astype(int)
        if color.min()>230: continue
        w=np.clip(np.median(sample(width,q))*12,1,14)
        loop=np.array_equal(q[0],q[-1])
        pts=approximate_polygon(q[:,::-1]+.5,tolerance=.4)
        if loop and not np.array_equal(pts[0],pts[-1]):
            pts=np.vstack([pts,pts[0]])
        if len(pts)>1:
            if sum(pts[0])>sum(pts[-1]): pts=pts[::-1]
            strokes.append(pen(pts,'#%02x%02x%02x'%tuple(color),w))
    strokes.sort(key=lambda s:-np.linalg.norm(np.diff(s['points'],axis=0),axis=1).sum())
    return make_board(strokes)

class Painter:
    def __init__(self,path=ROOT/'models'/'draw.pt',device='cpu'):
        self.device=device
        if device=='cpu': torch.set_num_threads(4)
        self.net=DrawJEPA()
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.net.load_state_dict(state['weights'])
        self.net.to(device).eval()
        self.step=state['step']

    @torch.inference_mode()
    def predict(self,source):
        rgb=prepare(source)
        x=torch.from_numpy(1-rgb.astype('float32')/255).permute(2,0,1).unsqueeze(0).to(self.device)
        return decode(rgb,self.net(x)[0].cpu().numpy())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--out',type=Path,default=Path('drawing'))
    p.add_argument('--model',type=Path,default=ROOT/'models'/'draw.pt')
    args=p.parse_args()
    doc=Painter(args.model).predict(args.image)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    svg=to_svg(doc)
    args.out.with_suffix('.svg').write_text(svg,'utf8')
    args.out.with_suffix('.png').write_bytes(bake(svg))
    print(len(doc['strokes']),'strokes')
