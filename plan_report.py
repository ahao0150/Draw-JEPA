"""用已回放的同一输入生成逐档和减半笔数对照。"""
from pathlib import Path
import json
from PIL import Image,ImageDraw
from evaluate import font
from hd_report import CROPS
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/plan'
HD=ROOT/'results/hd'

def report():
    stats={k:{(r['id'],r['ops']):r for r in json.loads((OUT/(k+'.json')).read_text())['rows']}
           for k in ['third','fourth','fifth','rule']}
    old=json.loads((HD/'metrics.json').read_text())
    stats['fourth'].update({(r['id'],42000):r['stage4'] for r in old['images']})
    def panel(rows,columns,filename,title,small=False):
        cell=280 if small else 340
        w=(cell+16)*len(columns)+32
        page=Image.new('RGB',(w,156+len(rows)*(cell+54)),'#f1f3f9')
        pen=ImageDraw.Draw(page)
        pen.text((26,15),title,font=font(28,True),fill='#17203e')
        note='裁剪同一处 170 × 170 区域，放大两倍。' if rows[0][2] else '原图与笔画回放图均以 1024 × 1024 渲染。'
        pen.text((28,61),note+' 标注为整图亮度 SSIM，越高越好。',font=font(17),fill='#525b74')
        for j,(engine,n) in enumerate(columns):
            tag={'inputs':'原始照片','third':'三阶段','fourth':'四阶段','fifth':'五阶段','rule':'规则规划'}[engine]
            if n:tag+=f' · {n:,} 笔'
            pen.text((24+j*(cell+16)+cell/2,111),tag,anchor='mm',font=font(18,True),fill='#5144cf' if engine=='fifth' else '#374560')
        for i,(key,name,crop) in enumerate(rows):
            y=142+i*(cell+54)
            pen.rounded_rectangle((16,y-8,w-16,y+cell+36),radius=12,fill='white')
            for j,(engine,n) in enumerate(columns):
                sub=HD/'inputs' if engine=='inputs' else HD/'stage4' if n==42000 else OUT/engine/str(n)
                image=Image.open(sub/(key+'.png')).convert('RGB')
                if crop:image=image.crop(crop)
                x=24+j*(cell+16)
                page.paste(image.resize((cell,cell),Image.Resampling.NEAREST if crop else Image.Resampling.LANCZOS),(x,y))
                label=name if engine=='inputs' else f"SSIM  {stats[engine][key,n]['ssim']:.4f}"
                pen.text((x+cell/2,y+cell+18),label,anchor='mm',font=font(16,True),fill='#5447ed' if engine=='fifth' else '#3a476a')
        page.save(OUT/filename)
    def matched(n):return [('inputs',0),('third',n),('fourth',n),('fifth',n)]
    for n in [5200,21000]:
        panel(CROPS,matched(n),f'details-{n}.png',f'同笔数对照   /   每张 {n:,} 笔')
        for kind,name in [('face','人像'),('fur','猫咪')]:
            rows=[(r['id'],name+'  '+r['id'].split('_')[1],None) for r in old['images'] if r['id'].startswith(kind)]
            panel(rows,matched(n),f'{kind}-{n}.png',name+'   /   全部高清留出图',True)
    panel([CROPS[i] for i in (0,1,3)],matched(5200),'preview.png','同样 5,200 笔   /   三、四、五阶段')
    panel(CROPS,[('inputs',0),('fourth',42000),('fifth',21000)],'half.png','笔数减半   /   第四阶段与第五阶段')
    panel([CROPS[i] for i in (0,2,4)],[('inputs',0),('rule',5200),('fifth',5200)],'rule.png','单独比较选笔策略   /   同用 5,200 笔')
if __name__=='__main__':report()
