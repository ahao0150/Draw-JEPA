"""随 scikit-image 安装的本地照片用于域外压力测试，不进入训练。"""
import skimage
from color_infer import ROOT,ColorPainter,prepare,Path
from evaluate_color import scores,raster
from PIL import Image,ImageOps
import json,io
def stress():
    m=ColorPainter()
    result={}
    sheet=Image.new('RGB',(768,512),'white')
    for i,name in enumerate(['coffee','chelsea','astronaut']):
        src=Path(skimage.__file__).parent/'data'/(name+'.png')
        original=ImageOps.fit(Image.open(src).convert('RGB'),(256,256),method=Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        original.save(buf,'PNG')
        doc=m.predict(buf)
        rendered=raster(doc)
        result[name]=dict(ops=len(doc['strokes']),**scores(original,rendered))
        sheet.paste(original,(i*256,0))
        sheet.paste(rendered,(i*256,256))
    sheet.save(ROOT/'results/color/stress.png')
    (ROOT/'results/color/stress.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':stress()
