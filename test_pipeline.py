import json, hashlib, io, unittest
from PIL import Image
from scipy.ndimage import binary_dilation
from board import ROOT, convert, bake, to_svg
from evaluate import iou, ink, raster
from infer import Painter

class TestPipeline(unittest.TestCase):
    def test_inputs(self):
        names, hashes = set(), set()
        for split,count,pens in [('train',100,480),('val',10,51)]:
            base=ROOT/'data'/split
            rows=json.loads((base/'index.json').read_text('utf8'))
            self.assertEqual(len(rows),count)
            self.assertEqual(sum(r['strokes'] for r in rows),pens)
            self.assertEqual(len(list(base.glob('*.svg'))),count)
            self.assertEqual(len(list(base.glob('*.png'))),count)
            subjects={r['name'] for r in rows}
            self.assertFalse(names & subjects)
            names.update(subjects)
            scores=[]
            for row in rows:
                src=base/row['id']
                svg=src.with_suffix('.svg').read_text('utf8')
                png=src.with_suffix('.png').read_bytes()
                digest=hashlib.sha256(png).hexdigest()
                self.assertNotIn(digest,hashes)
                hashes.add(digest)
                self.assertEqual(bake(svg),png)
                doc=json.loads(src.with_suffix('.json').read_text('utf8'))
                self.assertEqual(convert(svg),doc)
                self.assertEqual(len(doc['strokes']),row['strokes'])
                original=ink(Image.open(io.BytesIO(png)).convert('RGB'))
                replay=ink(raster(doc))
                # 曲线和折线在边缘的抗锯齿覆盖不同，逐像素检查双向偏移。
                self.assertFalse((original & ~binary_dilation(replay)).any(),src)
                self.assertFalse((replay & ~binary_dilation(original)).any(),src)
                scores.append(iou(original,replay))
            print(split,'PNG versus replay mean/min',sum(scores)/count,min(scores))
            self.assertGreater(sum(scores)/count,.99)

    def test_model(self):
        m=Painter()
        self.assertEqual(m.step,2500)
        buf=io.BytesIO()
        Image.new('RGB',(320,220),'white').save(buf,'PNG')
        self.assertEqual(m.predict(buf)['strokes'],[])
        camera=m.predict(ROOT/'data/train/022.png')['strokes']
        self.assertGreaterEqual(sum(s['points'][0]==s['points'][-1] for s in camera),3)
        for src in sorted((ROOT/'data/val').glob('*.png')):
            doc=m.predict(io.BytesIO(src.read_bytes()))
            saved=json.loads((ROOT/'results'/f'{src.stem}.json').read_text('utf8'))
            self.assertEqual(doc,saved)
            self.assertEqual(bake(to_svg(doc)),(ROOT/'results'/src.name).read_bytes())

if __name__=='__main__':
    unittest.main()
