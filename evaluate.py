"""锁定权重后评估十张独立图。标签只用于打分。"""
import hashlib, json, io
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw, ImageFont
from infer import Painter
from board import ROOT, bake, make_board, to_svg, dump

def raster(doc):
    return Image.open(io.BytesIO(bake(to_svg(doc)))).convert('RGB')

def ink(img):
    return np.asarray(img).min(2)<200

def iou(a,b):
    return np.logical_and(a,b).sum()/max(1,np.logical_or(a,b).sum())

def score(truth,pred):
    masks=lambda doc: [ink(raster(make_board([s]))) for s in doc['strokes']]
    a,b=masks(truth),masks(pred)
    if not b: return 0
    matrix=np.array([[iou(x,y) for y in b] for x in a])
    match=linear_sum_assignment((matrix>=.5)*100+matrix,maximize=True)
    return int((matrix[match]>=.5).sum())

def font(size,bold=False):
    try: return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size)
    except OSError: return ImageFont.load_default(size)

def evaluate():
    base=ROOT/'data'/'val'
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    m=Painter()
    rows=json.loads((base/'index.json').read_text('utf8'))
    assert len(rows)==10
    sheet=Image.new('RGB',(1240,1370),'#f2f4f9')
    d=ImageDraw.Draw(sheet)
    d.text((38,23),'笔序    /    独立线稿验证',font=font(34,True),fill='#18233c')
    d.text((40,82),'每组从左至右为输入图片、模型逐笔重画、像素差异',font=font(20),fill='#5b6881')
    d.text((732,82),'原图独有',font=font(20,True),fill='#d33e3a')
    d.text((838,82),'重画独有',font=font(20,True),fill='#3271db')
    d.text((944,82),'两者重合',font=font(20,True),fill='#909db3')
    for i,r in enumerate(rows):
        key=r['id']
        src=base/(key+'.png')
        pred=m.predict(src)
        dump(out/(key+'.json'),pred)
        svg=to_svg(pred)
        (out/(key+'.svg')).write_text(svg,'utf8')
        (out/(key+'.png')).write_bytes(bake(svg))
        gt=json.loads((base/(key+'.json')).read_text('utf8'))
        original=Image.open(src).convert('RGB')
        rendered=raster(pred)
        a,b=ink(original),ink(rendered)
        diff=np.full((256,256,3),255,dtype='uint8')
        diff[a&b]=[166,178,199]
        diff[a&~b]=[225,46,42]
        diff[b&~a]=[34,100,234]
        r.update(iou=round(float(iou(a,b)),5),predicted=len(pred['strokes']),matched=score(gt,pred),
                 rgb_mae_on_union=round(float(np.abs(np.asarray(original,dtype=float)-np.asarray(rendered))[a|b].mean()),2))
        x,y=32+i%2*596,130+i//2*244
        d.rounded_rectangle((x,y,x+578,y+228),radius=16,fill='white')
        for j,im in enumerate([original,rendered,Image.fromarray(diff)]):
            sheet.paste(im.resize((176,176),Image.Resampling.LANCZOS),(x+13+j*189,y+47))
        d.text((x+17,y+13),key+'   '+r['name'],font=font(20,True),fill='#242c47')
        d.text((x+196,y+14),f"原 {r['strokes']} 笔   重画 {r['predicted']} 笔",font=font(18),fill='#445470')
        d.text((x+428,y+14),f"IoU  {r['iou']:.1%}",font=font(18,True),fill='#494ac4')
    sheet.save(out/'comparison.png')
    total=lambda k:sum(r[k] for r in rows)
    summary=dict(step=m.step,sha256=hashlib.sha256((ROOT/'models/draw.pt').read_bytes()).hexdigest(),
                 mean_iou=total('iou')/len(rows),mean_rgb_mae=total('rgb_mae_on_union')/len(rows),
                 true=total('strokes'),predicted=total('predicted'),matched=total('matched'),
                 stroke_F1=2*total('matched')/(total('strokes')+total('predicted')),
                 count_exact=sum(r['strokes']==r['predicted'] for r in rows))
    print(summary)
    (out/'metrics.json').write_text(json.dumps(dict(summary=summary,images=rows),ensure_ascii=False,indent=2),'utf8')

if __name__=='__main__': evaluate()
