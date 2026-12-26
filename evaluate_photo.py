"""锁定模型，对相同输入的多组操作文件分别重绘并计分。"""
import hashlib,json,io
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity
from photo_cases import cases,export,OUT,encode
from board import ROOT
from evaluate_color import scores
from photo_infer import PhotoPainter,compose
from paint import to_svg
from board import bake

# 使用原图预先框选，左上、右下，右下边界不含。眼睛、鼻子、嘴分别评分。
FACES=[
 [(59,88,188,128),(97,122,154,163),(83,158,176,196)],
 [(53,99,177,139),(87,133,145,171),(77,168,160,203)],
 [(54,61,131,93),(61,89,102,114),(55,111,121,142)],
 [(80,117,181,147),(100,142,149,179),(95,181,166,210)],
 [(63,124,183,169),(88,163,145,202),(78,196,161,230)],
 [(82,65,158,93),(93,89,129,111),(90,106,156,135)],
 [(75,112,191,154),(108,146,161,180),(99,176,169,206)],
 [(76,100,180,142),(100,133,152,174),(92,169,165,207)]]
FUR=[(48,32,112,81),(81,78,167,103),(68,52,134,87),(157,48,204,82),
     (102,85,191,120),(138,96,202,126),(113,76,227,146),(55,125,123,188)]
HAIR={0:(60,0,189,39),1:(50,1,181,39),4:(44,13,194,91),5:(76,14,154,45),6:(52,12,181,82),7:(66,13,188,72)}
def measure(img,rendered,idx):
    stats=scores(img,rendered)
    def lum(im):return np.asarray(im,dtype='float32')@np.array([.299,.587,.114],dtype='float32')
    a,b=lum(img),lum(rendered)
    la,lb=gaussian_filter(a,3),gaussian_filter(b,3)
    stats['light_mae']=round(float(np.mean(abs(la-lb))),4)
    stats['texture_mae']=round(float(np.mean(abs((a-la)-(b-lb)))),4)
    boxes={}
    if idx<8:
        boxes.update(zip(['eyes','nose','mouth'],FACES[idx]))
        if idx in HAIR:boxes['hair']=HAIR[idx]
    elif idx<16:boxes['fur']=FUR[idx-8]
    for k,(x,y,u,v) in boxes.items():
        stats[k]=round(float(structural_similarity(a[y:v,x:u],b[y:v,x:u],data_range=255)),5)
    return stats

def run():
    m=PhotoPainter()
    assert m.step==3600
    rows=[]
    for i,(key,group,img) in enumerate(cases()):
        photo=encode(img)
        assert photo==(OUT/'inputs'/(key+'.png')).read_bytes()
        rgb=np.array(img,dtype='float32')
        fields=m.fields(rgb)
        path=OUT/'stage2'/(key+'.json')
        old=json.loads(path.read_text('utf8'))
        budget=len(old['strokes'])
        row={'id':key,'group':group,'input_sha256':hashlib.sha256(photo).hexdigest()}
        for variant in ['stage2','equal','stage3','constant']:
            if variant=='stage2':doc=old
            elif variant=='constant':
                # 保留相同的色块拟合和残差细描算法，屏蔽照片网络的空间预测。
                constant=np.full_like(fields,.5)
                constant[4:7]=rgb.transpose(2,0,1)/255
                doc=compose(rgb,constant,budget)
            else: doc=compose(rgb,fields,budget if variant=='equal' else 5200)
            if variant=='constant':
                rendered=Image.open(io.BytesIO(bake(to_svg(doc)))).convert('RGB')
            elif variant=='stage2':
                rendered=Image.open(io.BytesIO(bake(to_svg(doc)))).convert('RGB')
                assert np.array_equal(rendered,Image.open(OUT/variant/(key+'.png')).convert('RGB'))
            else:
                rendered=export(OUT/variant,key,doc)
            row[variant]=dict(ops=len(doc['strokes']),points=sum(len(s['points']) for s in doc['strokes']),
                              **measure(img,rendered,i))
        print(key,*[row[k]['ssim'] for k in ['stage2','equal','stage3','constant']],flush=True)
        rows.append(row)
    groups=dict(held=rows[:16],faces=rows[:8],cats=rows[8:16],previous=rows[16:19],textures=rows[19:],all=rows)
    summary={}
    for name,subset in groups.items():
        summary[name]={}
        for v in ['stage2','equal','stage3','constant']:
            metrics=set().union(*(r[v] for r in subset))
            summary[name][v]={k:round(float(np.mean([r[v][k] for r in subset if k in r[v]])),5) for k in sorted(metrics)}
    sha=lambda path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    report=dict(parent=sha('models/color/color.pt'),weights=sha('models/photo/photo.pt'),summary=summary,
                roi=dict(face=FACES,fur=FUR,hair=HAIR),images=rows)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),'utf8')
    print(summary['held'])
if __name__=='__main__':run()
