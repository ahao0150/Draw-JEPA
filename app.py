"""只绑定本机，图片在内存里推理。"""
import io
import json
import threading
import argparse
import webbrowser
from PIL import UnidentifiedImageError, Image
from flask import Flask, request, send_from_directory, abort, jsonify, send_file
from PIL import ImageOps
from pathlib import Path
import skimage
from board import ROOT
from infer import Painter,prepare
from color_infer import ColorPainter
import numpy as np
from photo_infer import PhotoPainter
from hd_infer import HDPainter,prepare_hd,compose_hd
from plan_infer import PlanPainter
from world_infer import WorldPainter
from joint_infer import JointPainter
from split_infer import SplitPainter

app=Flask(__name__,static_folder='web',static_url_path='/ui')
app.config['MAX_CONTENT_LENGTH']=12*1024*1024
examples=ROOT/'data'/'val'
names={r['id']:r['name'] for r in json.loads((examples/'index.json').read_text('utf8'))}
color_examples=ROOT/'data/color/val'
color_names={'c'+r['id']:r['name'] for r in json.loads((color_examples/'index.json').read_text('utf8'))}
lock=threading.Lock()
model=None
color_model=None
photo_model=None
hd_model=None
plan_model=None
world_model=None
joint_model=None
split_model=None
adapted_model=None
hd_examples={'hfur_0589':'窗边','hfur_0811':'幼猫','hfur_0939':'黑猫','hfur_0857':'猫咪'}
photos={'pchelsea':'猫咪','pcoffee':'咖啡','pbrick':'砖墙','pgrass':'草地','pgravel':'砂石'}
if not all((ROOT/'results/hd/inputs'/(k[1:]+'.png')).is_file() for k in hd_examples):
    hd_examples={'h'+k[1:]:v for k,v in photos.items()}

def choose_mode(rgb):
    if (rgb.min(axis=2)>244).mean()>.72:return 'line'
    # 局部亮度变化与色彩数量联合区分照片和彩色矢量图，灰度照片也可识别。
    y=rgb.astype('int16').mean(2)
    if (np.abs(np.diff(y,axis=1))>3).mean()>.23:return 'photo'
    return 'photo' if len(np.unique(rgb.reshape(-1,3),axis=0))>8500 else 'color'

@app.get('/')
def home():
    return app.send_static_file('index.html')

@app.get('/samples')
def catalog():
    items={'color':color_names,'photo':photos,'hd':hd_examples}.get(request.args.get('mode'),names)
    return jsonify([dict(id=k,name=v) for k,v in items.items()])

@app.get('/samples/<key>.png')
def png(key):
    if key in hd_examples or key in photos:
        hd=key in hd_examples
        folder=ROOT/'results'/('hd' if hd else 'photo')/'inputs'
        name=key[1:]+'.png'
        if (folder/name).is_file():
            return send_from_directory(folder,name)
        # 在没有本地基准照片的独立检出中，使用已安装的 scikit-image 示例。
        if 'p'+key[1:] not in photos:abort(404)
        side=1024 if hd else 256
        buf=io.BytesIO()
        with Image.open(Path(skimage.__file__).parent/'data'/name) as im:
            ImageOps.fit(im.convert('RGB'),(side,side),method=Image.Resampling.LANCZOS).save(buf,'PNG')
        buf.seek(0)
        return send_file(buf,mimetype='image/png')
    if key in color_names:return send_from_directory(color_examples,key[1:]+'.png')
    if key not in names: abort(404)
    return send_from_directory(examples,key+'.png')

@app.post('/predict')
def predict():
    global model,color_model,photo_model,hd_model,plan_model,adapted_model,world_model,joint_model,split_model
    if request.mimetype not in ['image/png','image/jpeg','image/webp']:
        return jsonify(error='请上传 PNG、JPEG 或 WebP 图片'),415
    try:
        source=io.BytesIO(request.get_data())
        mode=request.args.get('mode','auto')
        budget=request.args.get('budget',5200,type=int)
        if budget not in (5200,21000):
            return jsonify(error='请选择 5,200 或 21,000 笔'),400
        if mode=='auto':
            mode=choose_mode(prepare(source))
            if mode=='photo' and max(Image.open(source).size)>320:mode='world'
            source.seek(0)
        with lock:
            if mode=='split':
                if split_model is None:split_model=SplitPainter()
                doc=split_model.predict(source,budget)
            elif mode=='joint':
                if joint_model is None:joint_model=JointPainter()
                doc=joint_model.predict(source,budget)
            elif mode=='world':
                if plan_model is None:plan_model=PlanPainter()
                if world_model is None:world_model=WorldPainter(prior=plan_model)
                doc=world_model.predict(source,budget)
            elif mode=='plan':
                if plan_model is None:plan_model=PlanPainter()
                doc=plan_model.predict(source,budget)
            elif mode=='adapted':
                from plan_bench import Adapted
                if adapted_model is None:adapted_model=Adapted()
                rgb=prepare_hd(source)
                doc=compose_hd(rgb,adapted_model.fields(rgb),budget)
                doc['engine']='adapted'
            elif mode=='fixed':
                if hd_model is None:hd_model=HDPainter()
                doc=hd_model.predict(source,budget)
                doc['engine']='fixed'
            elif mode=='hd':
                if hd_model is None:hd_model=HDPainter()
                doc=hd_model.predict(source)
            elif mode=='photo':
                if photo_model is None:photo_model=PhotoPainter()
                doc=photo_model.predict(source)
            elif mode=='color':
                if color_model is None:color_model=ColorPainter()
                doc=color_model.predict(source)
            else:
                if model is None:model=Painter()
                doc=model.predict(source)
        return jsonify(doc)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        return jsonify(error=str(exc) if isinstance(exc,ValueError) else '无法读取图片'),400

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--open',action='store_true')
    args=p.parse_args()
    model=Painter()
    if args.open:
        threading.Timer(.8,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
    app.run('127.0.0.1',args.port,debug=False,use_reloader=False)
