"""重用同一组局部框，整图评分与局部统一展示。"""
from pathlib import Path
import json
from PIL import Image,ImageDraw
from evaluate import font
from hd_report import CROPS

ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'world'
def panel(rows,n,name,caption,cell=340):
    stats=[]
    for k,folder in [('fifth','plan'),('sixth','world')]:
        data=json.loads((ROOT/folder/(k+'.json')).read_text())
        stats.append({r['id']:r for r in data['rows'] if r['ops']==n})
    width=3*cell+80
    canvas=Image.new('RGB',(width,158+len(rows)*(cell+55)),'#f1f4fa')
    d=ImageDraw.Draw(canvas)
    d.text((24,15),caption+'    /    '+f'{n:,} 笔',fill='#132240',font=font(28,True))
    note='同一局部放大两倍。' if rows[0][2] else '缩略图仅用于展示。'
    d.text((24,65),note+'标注为 1024 × 1024 整张回放图与原图的亮度 SSIM。',font=font(16),fill='#505a7a')
    for j,(title,path) in enumerate([('原始照片',ROOT/'hd/inputs'),('五阶段 · 单笔收益',ROOT/'plan/fifth'/str(n)),('六阶段 · 隐空间推演',OUT/'sixth'/str(n))]):
        x=24+j*(cell+16)
        color='#5349dc' if j==2 else '#344264'
        d.text((x+cell/2,115),title,font=font(18,True),fill=color,anchor='mm')
        for i,(key,label,box) in enumerate(rows):
            y=144+i*(cell+55)
            d.rounded_rectangle((x-6,y-8,x+cell+6,y+cell+37),radius=8,fill='white')
            im=Image.open(path/(key+'.png')).convert('RGB')
            if box:im=im.crop(box)
            canvas.paste(im.resize((cell,cell),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y))
            info=label if not j else f"SSIM   {stats[j-1][key]['ssim']:.4f}"
            d.text((x+cell/2,y+cell+18),info,font=font(16,True),fill=color,anchor='mm')
    canvas.save(OUT/name)

def run():
    panel([CROPS[i] for i in [0,1,3]],5200,'preview.png','同笔数对照')
    val=json.loads((ROOT/'hd/metrics.json').read_text())['images']
    for n in [5200,21000]:
        panel(CROPS,n,f'detail-{n}.png','眼睛、发丝与边缘')
        for prefix,title in [('face','人像'),('fur','猫咪')]:
            rows=[(r['id'],r['id'],None) for r in val if r['id'].startswith(prefix)]
            panel(rows,n,f'{prefix}-{n}.png',title+'留出集',390)
if __name__=='__main__':run()
