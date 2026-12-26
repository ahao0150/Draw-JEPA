"""全部输入由相同的 256×256 数据产生，第二阶段固定权重复测。"""
import io,json,hashlib
from pathlib import Path
import skimage
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from board import ROOT,dump,bake
from color_infer import ColorPainter
from paint import to_svg
from photo_data import BASE
from evaluate_color import scores,raster

OUT=ROOT/'results/photo'
def cases():
    rows=json.loads((BASE/'index.json').read_text('utf8'))
    for r in rows:
        if r['split']!='val':continue
        im=Image.open(BASE/'cache'/(r['id']+'.png')).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
        yield r['id'],r['kind'],im
    for name in ['coffee','chelsea','astronaut','brick','grass','gravel']:
        src=Path(skimage.__file__).parent/'data'/(name+'.png')
        im=ImageOps.fit(Image.open(src).convert('RGB'),(256,256),method=Image.Resampling.LANCZOS)
        yield name,'legacy' if name in ['coffee','chelsea','astronaut'] else 'texture',im

def encode(img):
    b=io.BytesIO()
    img.save(b,'PNG')
    return b.getvalue()

def export(out,key,doc):
    out.mkdir(exist_ok=True,parents=True)
    path=out/(key+'.json')
    dump(path,doc)
    reloaded=json.loads(path.read_text('utf8'))
    svg=to_svg(reloaded)
    assert '<image' not in svg and 'base64' not in svg
    (out/(key+'.png')).write_bytes(bake(svg))
    return Image.open(out/(key+'.png')).convert('RGB')

def baseline():
    m=ColorPainter()
    assert hashlib.sha256((ROOT/'models/color/color.pt').read_bytes()).hexdigest()==json.loads((ROOT/'results/color/metrics.json').read_text('utf8'))['summary']['sha256']
    (OUT/'inputs').mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(1024,4*280),'white')
    d=ImageDraw.Draw(sheet)
    for i,(key,group,img) in enumerate(cases()):
        img.save(OUT/'inputs'/(key+'.png'))
        if i<16:
            x,y=i%4*256,i//4*280
            sheet.paste(img,(x,y))
            d.text((x+8,y+258),key,fill='black')
    sheet.save(OUT/'inspect.png')
    for key,group,img in cases():
        doc=m.predict(io.BytesIO(encode(img)))
        b=export(OUT/'stage2',key,doc)
        print(key,len(doc['strokes']),scores(img,b),flush=True)
if __name__=='__main__':baseline()
