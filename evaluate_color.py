import json,io,hashlib
import numpy as np
from PIL import Image,ImageDraw
from skimage.metrics import structural_similarity,peak_signal_noise_ratio
from board import ROOT,bake,dump
from paint import to_svg,GRADS
from evaluate import font
from color_infer import ColorPainter,hexcolor

def flat(doc):
    # 保留形状，去掉渐变，仅用两端色的中间色重画。
    result=[]
    for s in doc['strokes']:
        op=s.copy()
        if op['tool'] in GRADS:
            op['color']=hexcolor(np.mean([list(bytes.fromhex(op[k][1:])) for k in ['color','color2']],0))
            op['tool']='pen' if op['tool']=='gradient' else 'fill'
        result.append(op)
    return {'strokes':result}

def raster(doc):
    return Image.open(io.BytesIO(bake(to_svg(doc)))).convert('RGB')

def scores(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return dict(mae=round(float(np.abs(a.astype(float)-b).mean()),3),
                psnr=round(float(peak_signal_noise_ratio(a,b)),3),
                ssim=round(float(structural_similarity(a,b,channel_axis=-1)),5))

def evaluate():
    base=ROOT/'data/color/val'
    rows=json.loads((base/'index.json').read_text('utf8'))
    out=ROOT/'results/color'
    out.mkdir(exist_ok=True,parents=True)
    sheet=Image.new('RGB',(1160,1710),'#f2f4fa')
    d=ImageDraw.Draw(sheet)
    d.text((26,19),'笔序   /   第二阶段彩色重画',font=font(29,True),fill='#202641')
    d.text((28,69),'每组左侧为输入图，右侧为操作文件独立渲染结果',font=font(18),fill='#565d7e')
    m=ColorPainter()
    for i,r in enumerate(rows):
        key=r['id']
        data=(base/(key+'.png')).read_bytes()
        original=Image.open(io.BytesIO(data)).convert('RGB')
        doc=m.predict(io.BytesIO(data))
        dump(out/(key+'.json'),doc)
        reloaded=json.loads((out/(key+'.json')).read_text('utf8'))
        svg=to_svg(reloaded)
        assert '<image' not in svg and 'base64' not in svg
        (out/(key+'.svg')).write_text(svg,'utf8')
        (out/(key+'.png')).write_bytes(bake(svg))
        pred=raster(reloaded)
        r.update(**scores(original,pred),flat=scores(original,raster(flat(doc))),ops=len(doc['strokes']),
                 gradients=sum(s['tool'] in GRADS for s in doc['strokes']))
        x,y=24+i%2*566,110+i//2*318
        d.rounded_rectangle((x,y,x+546,y+304),radius=12,fill='white')
        d.text((x+12,y+8),r['name']+f"   /   {r['ops']} 笔",font=font(17,True),fill='#28304a')
        d.text((x+284,y+8),f"SSIM {r['ssim']:.3f}     {r['psnr']:.1f} dB",font=font(17,True),fill='#5447ed')
        sheet.paste(original,(x+12,y+37))
        sheet.paste(pred,(x+278,y+37))
        print(key,r['ops'],r['gradients'],r['mae'],r['ssim'])
    sheet.save(out/'comparison.png')
    summary=dict(step=m.step,sha256=hashlib.sha256((ROOT/'models/color/color.pt').read_bytes()).hexdigest())
    for k in ['mae','psnr','ssim','ops','gradients']:
        summary[k]=round(float(np.mean([r[k] for r in rows])),5)
        if k in rows[0]['flat']:
            summary['flat_'+k]=round(float(np.mean([r['flat'][k] for r in rows])),5)
    print(summary)
    (out/'metrics.json').write_text(json.dumps(dict(summary=summary,images=rows),ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':evaluate()
