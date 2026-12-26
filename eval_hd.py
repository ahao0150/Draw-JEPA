"""同分辨率盲重画，保存 JSON 后再独立渲染计分。"""
import hashlib,json,time
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from skimage.metrics import structural_similarity
from hd_cases import OUT,cases,render
from hd_infer import HDPainter,prepare_hd,compose_hd,dump,ROOT

def luminance(x):
    return np.asarray(x,dtype='float32')@np.array([.299,.587,.114],dtype='float32')

def metrics(ref,pred):
    assert ref.size==pred.size==(1024,1024)
    a,b=luminance(ref),luminance(pred)
    diff=np.asarray(ref,dtype='float32')-np.asarray(pred,dtype='float32')
    def grad(z):
        dy,dx=np.gradient(gaussian_filter(z,.85))
        return dx,dy
    dx,dy=grad(a)
    # 按参考图选取斜向强边缘。梯度向量误差同时反映方向偏差和模糊。
    oblique=(np.minimum(abs(dx),abs(dy))>.28*np.maximum(abs(dx),abs(dy)))&(np.hypot(dx,dy)>8)
    ex,ey=grad(b-a)
    smooth=gaussian_filter(a*a,3)-gaussian_filter(a,3)**2<25
    hf=(b-a)-gaussian_filter(b-a,2)
    # 检测旧 4 像素格线上多出的亮度跳变。
    def steps(z):
        v=np.abs(np.diff(z,axis=1))
        h=np.abs(np.diff(z,axis=0))
        on=np.r_[v[:,3::4].ravel(),h[3::4].ravel()].mean()
        return (on-(v.mean()+h.mean())*.5)*4/3
    out=dict(ssim=structural_similarity(a,b,data_range=255),psnr=10*np.log10(255**2/np.mean(diff*diff)),
             mae=np.abs(diff).mean(),slanted=np.hypot(ex,ey)[oblique].mean(),
             smooth=np.abs(hf)[smooth].mean(),grid=abs(steps(b)-steps(a)))
    return {k:round(float(v),6) for k,v in out.items()}

def evaluate():
    m=HDPainter()
    assert m.step==2400
    rows=[]
    for r in cases():
        key=r['id']
        src=OUT/'inputs'/(key+'.png')
        ref=Image.open(src).convert('RGB')
        rgb=prepare_hd(src)
        f=m.fields(rgb)
        record=dict(id=key,original=r['size'],fields=list(f.shape))
        for tag,n in [('stage3',5200),('same',5200),('stage4',42000)]:
            target=OUT/tag
            target.mkdir(exist_ok=True)
            path=target/(key+'.json')
            t=time.time()
            if tag!='stage3':dump(path,compose_hd(rgb,f,n))
            doc=json.loads(path.read_text('utf8'))
            assert len(doc['strokes'])==n
            assert doc['size']==(256 if tag=='stage3' else 1024)
            dest=path.with_suffix('.png')
            if tag!='stage3':dest.write_bytes(render(doc))
            record[tag]=dict(ops=n,**metrics(ref,Image.open(dest).convert('RGB')))
            print(key,tag,record[tag],round(time.time()-t,2),flush=True)
        rows.append(record)
    summary={tag:{k:round(float(np.mean([r[tag][k] for r in rows])),6) for k in rows[0][tag]}
             for tag in ('stage3','same','stage4')}
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('models/hd/hd.pt','models/photo/photo.pt')}
    (OUT/'metrics.json').write_text(json.dumps(dict(hashes=hashes,mean=summary,images=rows),indent=2),'utf8')
    print(summary)
if __name__=='__main__':evaluate()
