"""从输入、权重到操作文件与实际画板的回归测试。"""
from pathlib import Path
import io,json,hashlib,unittest
from tempfile import TemporaryDirectory
from PIL import Image
import numpy as np
from board import ROOT,bake
from paint import to_svg
from color_infer import ColorPainter

class ColorTests(unittest.TestCase):
    def test_sources(self):
        seen=set()
        for name,count in [('train',240),('val',10)]:
            base=ROOT/'data/color'/name
            rows=json.loads((base/'index.json').read_text('utf8'))
            self.assertEqual(len(rows),count)
            for row in rows:
                p=base/row['id']
                doc=json.loads(p.with_suffix('.json').read_text('utf8'))
                svg=to_svg(doc)
                self.assertEqual(svg,p.with_suffix('.svg').read_text('utf8'))
                png=p.with_suffix('.png').read_bytes()
                self.assertEqual(bake(svg),png)
                key=hashlib.sha256(png).hexdigest()
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_predictions(self):
        painter=ColorPainter()
        self.assertEqual(painter.step,3200)
        out=ROOT/'results/color'
        for p in sorted((ROOT/'data/color/val').glob('*.png')):
            doc=painter.predict(io.BytesIO(p.read_bytes()))
            self.assertEqual(doc,json.loads((out/(p.stem+'.json')).read_text('utf8')))
            self.assertEqual(bake(to_svg(doc)),(out/p.name).read_bytes())
            self.assertTrue(any(s['tool']=='linear' for s in doc['strokes']))
            self.assertNotIn('<image',to_svg(doc))

    def test_browser(self):
        from playwright.sync_api import sync_playwright
        with sync_playwright() as driver,TemporaryDirectory() as tmp:
            browser=driver.chromium.launch(channel='msedge',headless=True)
            page=browser.new_page(viewport=dict(width=1400,height=880))
            page.set_default_timeout(15000)
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto('http://127.0.0.1:8765/')
            def count(n):
                page.wait_for_function(f'document.querySelector("#count").textContent==="{n}"')
            def save(ext):
                page.click('#export')
                with page.expect_download() as dl:
                    page.click(f'[data-save="{ext}"]')
                dest=Path(tmp)/('file.'+ext)
                dl.value.save_as(dest)
                return dest.read_bytes()
            def parity(target):
                a=np.asarray(Image.open(io.BytesIO(save('png'))).convert('RGB').resize((256,256)),float)
                b=np.asarray(Image.open(io.BytesIO(target)).convert('RGB'),float)
                print('Canvas vs SVG MAE',np.abs(a-b).mean())
                self.assertLess(np.abs(a-b).mean(),2.5)
            count(189)
            page.wait_for_timeout(300)
            page.screenshot(path='results/color/board.png')
            self.assertEqual(json.loads(save('json')),json.loads((ROOT/'results/color/001.json').read_text('utf8')))
            parity((ROOT/'results/color/001.png').read_bytes())
            page.select_option('#speed',label='8×')
            page.click('#play')
            page.wait_for_function("document.querySelector('#counter').textContent!=='189 / 189 笔'")
            page.wait_for_function("document.querySelector('#counter').textContent==='189 / 189 笔'")
            page.set_input_files('#imageFile','data/color/val/006.png')
            count(271)
            self.assertEqual(json.loads(save('json')),json.loads((ROOT/'results/color/006.json').read_text('utf8')))
            page.click('#new')
            r=page.locator('canvas').bounding_box()
            expected=['pen','marker','soft','gradient','fill','linear','radial']
            for j,tool in enumerate(expected):
                page.click('[data-brush="'+tool+'"]')
                x=r['x']+50+(j%3)*175
                y=r['y']+60+(j//3)*170
                page.mouse.move(x,y)
                page.mouse.down()
                page.mouse.move(x+120,y+20,steps=5)
                page.mouse.move(x+100,y+125,steps=5)
                page.mouse.move(x+5,y+100,steps=5)
                page.mouse.up()
                count(j+1)
            page.locator('.stroke').nth(5).click()
            page.click('#rotate')
            page.locator('#alpha').press('ArrowLeft')
            data=json.loads(save('json'))
            self.assertEqual([s['tool'] for s in data['strokes']],expected)
            self.assertTrue('axis' in data['strokes'][5])
            self.assertEqual(data['strokes'][5]['opacity'],.99)
            svg=save('svg').decode()
            self.assertIn('linearGradient',svg)
            self.assertIn('radialGradient',svg)
            self.assertNotIn('<image',svg)
            parity(bake(svg))
            parity(bake(to_svg(data)))
            page.click('#new')
            page.set_input_files('#jsonFile',dict(name='brushes.json',mimeType='application/json',buffer=json.dumps(data).encode()))
            count(7)
            self.assertEqual(json.loads(save('json')),data)
            self.assertFalse(errors,errors)
            browser.close()
if __name__=='__main__':unittest.main(verbosity=2)
