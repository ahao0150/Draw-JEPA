"""画板交换格式。points[0] 落笔，后续坐标移动，数组结束抬笔。"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import resvg_py
from svgpathtools import parse_path

ROOT = Path(__file__).resolve().parent
SIZE = 256

def make_board(strokes):
    return dict(format='draw-jepa/1', size=SIZE, strokes=strokes)

def pen(points, color, width):
    return dict(tool='pen', color=color, width=round(float(width), 2),
                points=np.asarray(points, dtype=float).round(2).tolist())

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, separators=(',', ':')), 'utf8')

def bake(svg):
    return resvg_py.svg_to_bytes(svg_string=svg, width=SIZE, height=SIZE, background='white', skip_system_fonts=True)

def to_svg(doc):
    body = []
    for s in doc['strokes']:
        points = s['points']
        d = 'M' + ' L'.join(f'{x} {y}' for x,y in (points if len(points)>1 else points*2))
        body.append(f'<path d="{d}" stroke="{s["color"]}" stroke-width="{s["width"]}"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" fill="none" '
            'stroke-linecap="round" stroke-linejoin="round">'+''.join(body)+'</svg>')

def convert(svg):
    """仅支持此数据集的独立描边路径，按文档顺序采样并保留各段端点。"""
    root = ET.fromstring(svg)
    x0,y0,w,h = map(float,root.attrib['viewBox'].split())
    if w != h or root.get('transform'):
        raise ValueError('需要正方形 viewBox 且已展开变换')
    scale = SIZE/w
    strokes = []
    for el in root:
        if not el.tag.endswith('}path') or el.get('transform') or el.get('fill',root.get('fill'))!='none':
            raise ValueError('仅支持无填充、无变换的 path')
        for path in parse_path(el.attrib['d']).continuous_subpaths():
            pts = [path.start]
            for seg in path:
                n = 1 if type(seg).__name__ == 'Line' else max(1,int(np.ceil(seg.length()*scale/2)))
                pts.extend(seg.point(i/n) for i in range(1,n+1))
            strokes.append(pen([((p.real-x0)*scale,(p.imag-y0)*scale) for p in pts],
                               el.attrib['stroke'],float(el.attrib['stroke-width'])*scale))
    return make_board(strokes)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('svg',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    dump(args.output,convert(args.svg.read_text('utf-8-sig')))
