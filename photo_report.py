"""在相同裁剪框和缩放比例下并排展示，保留全量 22 张。"""
import json
from PIL import Image,ImageDraw
from photo_cases import OUT
from evaluate import font

def panels(records,filename,title,crops=False):
    width,height=1248,124+len(records)*298
    sheet=Image.new('RGB',(width,height),'#edf1f8')
    d=ImageDraw.Draw(sheet)
    d.text((24,14),title,font=font(30,True),fill='#1c2442')
    sections=['inputs','stage2','equal','stage3']
    for j,name in enumerate(['原始照片','二阶段','三阶段 · 同笔数','三阶段 · 5,200 笔']):
        d.text((55+j*304,72),name,font=font(19,True),fill='#4444ab' if j>1 else '#485675')
    for i,(row,label,crop) in enumerate(records):
        y=110+i*298
        d.rounded_rectangle((12,y,1236,y+286),16,fill='#ffffff')
        for j,v in enumerate(sections):
            x=30+304*j
            im=Image.open(OUT/v/(row['id']+'.png')).convert('RGB')
            if crop:
                im=im.crop(crop)
            im.thumbnail((272,232),Image.Resampling.LANCZOS)
            if crop:
                ratio=min(272/im.width,232/im.height)
                im=im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.NEAREST)
            sheet.paste(im,(x+136-im.width//2,y+12+(232-im.height)//2))
            text=label if j==0 else f"{row[v]['ops']:,} 笔    SSIM {row[v]['ssim']:.3f}"
            d.text((x+136,y+264),text,font=font(17,j==0),fill='#5050b0' if j>1 else '#28324b',anchor='mm')
    sheet.save(OUT/filename)

def report():
    rows=json.loads((OUT/'metrics.json').read_text('utf8'))['images']
    panels([(rows[k],name,None) for k,name in [(0,'人像 01'),(4,'人像 05'),(9,'猫咪 02'),(10,'猫咪 03'),(20,'草地')]],
           'comparison.png','真实照片重画   /   相同输入与独立操作回放')
    panels([(rows[k],name,box) for k,name,box in [
        (0,'眼睛与眉毛',(45,81,132,150)),(4,'嘴唇与牙齿',(72,178,163,248)),
        (6,'头发明暗',(61,4,161,86)),(15,'猫眼与毛发',(151,92,247,172)),
        (16,'杯口光影',(75,9,180,98)),(21,'砂石纹理',(75,54,170,130))]],
        'details.png','局部放大   /   四列使用相同裁剪框，数值为整图 SSIM',True)
    for start,end,title,path in [(0,8,'人像留出集','faces'),(8,16,'猫咪留出集','cats'),
                                  (16,19,'二阶段原有照片复测','previous'),(19,22,'额外纹理测试','textures')]:
        panels([(r,r['id'],None) for r in rows[start:end]],path+'.png',title)
if __name__=='__main__':report()
