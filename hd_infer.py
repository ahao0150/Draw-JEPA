"""完整 1024×1024 输入、网络输出场、笔刷拟合和导出。"""
import argparse,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from board import ROOT,dump
from paint import to_svg
from hd_model import HDJEPA
from hd_brush import solve_brushes,N
from photo_infer import colors_hex
from hd_cases import render

def prepare_hd(source):
    with Image.open(source) as img:
        if img.width*img.height>32000000:raise ValueError('图片超过 3200 万像素')
        img=ImageOps.contain(ImageOps.exif_transpose(img).convert('RGBA'),(N,N),Image.Resampling.LANCZOS)
        bg=Image.new('RGB',(N,N),'white')
        bg.paste(img,((N-img.width)//2,(N-img.height)//2),img)
        return np.array(bg,dtype='float32')

def compose_hd(rgb,fields,budget=42000):
    if not 2500<=budget<=64000:raise ValueError('笔数应在 2500 至 64000 之间')
    bg,shapes,cols,_=solve_brushes(rgb,fields,budget-1)
    ops=[dict(tool='fill',color=colors_hex(bg[None])[0],width=1,points=[[0,0],[N,0],[N,N],[0,N]])]
    for (x,y,a,b,r,core),color in zip(shapes.tolist(),colors_hex(cols)):
        ops.append(dict(tool='air',points=[[x,y],[round(x+a,2),round(y+b,2)]],
                        width=round(2*r,2),color=color,core=round(core,2)))
    return dict(format='draw-jepa/3',engine='hd',size=N,strokes=ops)

class HDPainter:
    def __init__(self,path=ROOT/'models/hd/hd.pt',device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(6)
        self.net=HDJEPA()
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.step=state['step']
        self.net.load_state_dict(state['weights'])
        self.net.to(self.device,memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def fields(self,rgb):
        assert rgb.shape==(N,N,3)
        x=torch.from_numpy(1-rgb.astype('float32')/255).permute(2,0,1)[None].to(self.device)
        out=self.net(x)[0].cpu().numpy()
        assert out.shape==(16,N,N) and np.isfinite(out).all()
        return out

    def predict(self,source,budget=42000):
        rgb=prepare_hd(source)
        return compose_hd(rgb,self.fields(rgb),budget)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--model',type=Path,default=ROOT/'models/hd/hd.pt')
    p.add_argument('--budget',type=int,default=42000)
    p.add_argument('--out',type=Path,default=Path('hd-output'))
    args=p.parse_args()
    doc=HDPainter(args.model).predict(args.image,args.budget)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out.with_suffix('.json'),doc)
    args.out.with_suffix('.svg').write_text(to_svg(doc),'utf8')
    args.out.with_suffix('.png').write_bytes(render(doc))
    print(len(doc['strokes']),'operations')
