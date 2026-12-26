"""原图、第六阶段、第七阶段、第八阶段等比展示，保留全部八张留出图。"""
from pathlib import Path
import json
from PIL import Image,ImageDraw
from evaluate import font
from hd_report import CROPS

ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'split'

def panel(rows,n,name,caption,stats,cell=340):
    width=4*cell+96
    page=Image.new('RGB',(width,158+len(rows)*(cell+55)),'#f1f4fa')
    d=ImageDraw.Draw(page)
    d.text((24,15),caption+'   /   '+f'{n:,} 笔',fill='#172440',font=font(28,True))
    note='同一局部放大两倍。' if rows[0][2] else '缩略图仅用于展示。'
    d.text((24,65),note+'标注为 1024 × 1024 整张回放图的亮度 SSIM，越高越好。',font=font(16),fill='#505a7a')
    cols=[('原始照片',ROOT/'hd/inputs',None),('六阶段 · 独立训练',ROOT/'world/sixth'/str(n),'sixth'),
          ('七阶段 · 共享状态',ROOT/'joint'/str(n),'seventh'),('八阶段 · 分离状态',OUT/str(n),'eighth')]
    for j,(title,path,engine) in enumerate(cols):
        x=24+j*(cell+16)
        color='#5349dc' if j==3 else '#344264'
        d.text((x+cell/2,115),title,font=font(18,True),fill=color,anchor='mm')
        for i,(key,label,box) in enumerate(rows):
            y=144+i*(cell+55)
            d.rounded_rectangle((x-6,y-8,x+cell+6,y+cell+37),radius=8,fill='white')
            im=Image.open(path/(key+'.png')).convert('RGB')
            if box:im=im.crop(box)
            page.paste(im.resize((cell,cell),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y))
            info=label if not j else f"SSIM   {stats[key,n][engine]['ssim']:.6f}"
            d.text((x+cell/2,y+cell+18),info,font=font(16,True),fill=color,anchor='mm')
    page.save(OUT/name)

def run():
    results=json.loads((OUT/'metrics.json').read_text())
    stats={(r['id'],r['ops']):r for r in results['rows']}
    panel([CROPS[i] for i in [0,1,3]],5200,'preview.png','同笔数对照',stats)
    items=sorted(set(k for k,n in stats))
    for n in [5200,21000]:
        panel(CROPS,n,f'detail-{n}.png','眼睛、发丝与边缘',stats)
        for prefix,title in [('face','人像'),('fur','猫咪')]:
            rows=[(key,key,None) for key in items if key.startswith(prefix)]
            panel(rows,n,f'{prefix}-{n}.png',title+'留出集',stats,365)
if __name__=='__main__':run()
