"""全图与原坐标窗口。仅对截取后的对照图使用等比例放大。"""
import json
from PIL import Image,ImageDraw
from hd_cases import OUT
from evaluate import font

CROPS=[
    ('face_M001215','眼镜与眼睛',(334,242,504,412)),
    ('face_L000595','发丝与背景',(254,147,424,317)),
    ('face_T000486','衣领与皮肤',(323,538,493,708)),
    ('fur_0811','猫眼与反光',(380,413,550,583)),
    ('fur_0939','胡须与轮廓',(615,565,785,735)),
    ('fur_0857','毛发与阴影',(268,360,438,530))
]
def report():
    stats=json.loads((OUT/'metrics.json').read_text())
    byid={r['id']:r for r in stats['images']}
    def panel(sections,columns,filename,heading,note,width,cell):
        height=166+(cell+54)*len(sections)
        page=Image.new('RGB',(width,height),'#f1f3f9')
        pen=ImageDraw.Draw(page)
        pen.text((28,15),heading,font=font(30,True),fill='#1a2442')
        pen.text((30,64),note,font=font(17),fill='#515974')
        x0=round((width-cell*len(columns)-14*(len(columns)-1))/2)
        for j,(_,title) in enumerate(columns):
            pen.text((x0+j*(cell+14)+cell/2,122),title,anchor='mm',font=font(20,True),fill='#5347cd' if j==len(columns)-1 else '#354363')
        for i,(key,desc,crop) in enumerate(sections):
            y=150+(cell+54)*i
            pen.rounded_rectangle((x0-9,y-8,width-x0+9,y+cell+36),9,fill='white')
            for j,(v,_) in enumerate(columns):
                im=Image.open(OUT/v/(key+'.png')).convert('RGB')
                if crop:im=im.crop(crop)
                im=im.resize((cell,cell),Image.Resampling.NEAREST if crop else Image.Resampling.LANCZOS)
                x=x0+j*(cell+14)
                page.paste(im,(x,y))
                if j==0:label=desc
                elif crop:label='斜边误差  %.2f'%byid[key][v]['slanted']
                else:label='SSIM   %.4f'%byid[key][v]['ssim']
                pen.text((x+cell/2,y+cell+17),label,anchor='mm',font=font(15,j==0),fill='#43516c')
        page.save(OUT/filename)
    cols=[('inputs','原始照片'),('stage3','三阶段 · 5,200 笔'),('same','四阶段 · 5,200 笔'),('stage4','四阶段 · 42,000 笔')]
    panel(CROPS,cols,'details.png','局部对照   /   色块与阶梯边缘','每格截取同一处 170 × 170 像素，放大两倍。标注为整图斜边梯度误差，越低越好。',1460,340)
    panel([CROPS[i] for i in (0,1,3)], [cols[i] for i in (0,1,3)],'preview.png','放大看细节   /   第三、四阶段对比','同一张高清输入，同一处裁剪。整图斜边误差越低越好。',1100,340)
    for kind,name in [('face','人像'),('fur','猫咪')]:
        selected=[(r['id'],name+'  '+r['id'].split('_')[1],None) for r in stats['images'] if r['id'].startswith(kind)]
        panel(selected,cols,kind+'.png',name+'   /   全部留出样本','原图与操作文件均以 1024 × 1024 像素计分。图中缩小展示。',1440,336)
if __name__=='__main__':report()
