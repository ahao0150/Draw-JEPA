"""以同一高清输入对比第三阶段。直接把第三阶段矢量操作放大重画。"""
import io,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import resvg_py
from hd_data import BASE,image
from board import ROOT,dump
from photo_infer import PhotoPainter
from paint import to_svg
OUT=ROOT/'results/hd'

def cases(split='val'):
    return [r for r in json.loads((BASE/'index.json').read_text()) if r['split']==split]

def render(doc):
    svg=to_svg(doc)
    assert '<image' not in svg and 'base64' not in svg
    return resvg_py.svg_to_bytes(svg_string=svg,width=1024,height=1024,background='white',skip_system_fonts=True)

def baseline():
    parent=hashlib.sha256((ROOT/'models/photo/photo.pt').read_bytes()).hexdigest()
    assert parent==json.loads((ROOT/'results/photo/metrics.json').read_text())['weights']
    (OUT/'inputs').mkdir(exist_ok=True,parents=True)
    (OUT/'stage3').mkdir(exist_ok=True)
    m=PhotoPainter()
    for r in cases():
        name=r['id']
        src=OUT/'inputs'/(name+'.png')
        image(r).save(src)
        doc=m.predict(src,5200)
        base=OUT/'stage3'/name
        dump(base.with_suffix('.json'),doc)
        base.with_suffix('.png').write_bytes(render(doc))
        print(name,len(doc['strokes']),flush=True)
if __name__=='__main__':baseline()
