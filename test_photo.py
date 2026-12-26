import unittest,io,json,hashlib,itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from board import ROOT,bake
from paint import to_svg
from photo_data import BASE
from photo_cases import OUT

class PhotoTests(unittest.TestCase):
    def test_inputs(self):
        meta=json.loads((ROOT/'models/photo/training.json').read_text('utf8'))
        self.assertEqual(meta['log'][-1]['step'],3600)
        self.assertEqual(meta['config']['parent'],hashlib.sha256((ROOT/'models/color/color.pt').read_bytes()).hexdigest())
        self.assertEqual(meta['config']['index'],hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest())
        rows=json.loads((BASE/'index.json').read_text('utf8'))
        self.assertEqual(sum(r['split']=='train' for r in rows),637)
        self.assertEqual(len(rows),len({r['sha256'] for r in rows}))
        for r1,r2 in itertools.combinations(rows,2):
            self.assertGreaterEqual((int(r1['fingerprint'],16)^int(r2['fingerprint'],16)).bit_count(),32)

    def test_compare(self):
        data=json.loads((OUT/'metrics.json').read_text('utf8'))
        self.assertEqual(data['weights'],hashlib.sha256((ROOT/'models/photo/photo.pt').read_bytes()).hexdigest())
        self.assertEqual(len(data['images']),22)
        for r in data['images']:
            self.assertEqual(r['stage2']['ops'],r['equal']['ops'])
            self.assertEqual(hashlib.sha256((OUT/'inputs'/(r['id']+'.png')).read_bytes()).hexdigest(),r['input_sha256'])
            for folder in ['stage2','equal','stage3']:
                src=OUT/folder/r['id']
                doc=json.loads(src.with_suffix('.json').read_text('utf8'))
                self.assertEqual(len(doc['strokes']),r[folder]['ops'])
                self.assertEqual(bake(to_svg(doc)),src.with_suffix('.png').read_bytes())

    def test_web(self):
        with sync_playwright() as driver,TemporaryDirectory() as temp:
            browser=driver.chromium.launch(channel='msedge',headless=True)
            page=browser.new_page(viewport=dict(width=1400,height=900))
            page.set_default_timeout(20000)
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto('http://127.0.0.1:8765')
            def count(n):
                page.wait_for_function(f"document.querySelector('#count').textContent==='{n}'")
            def save(ext):
                with page.expect_download() as dl:
                    page.click('#export')
                    page.click(f'[data-save="{ext}"]')
                file=Path(temp)/('drawing.'+ext)
                dl.value.save_as(file)
                return file.read_bytes()
            count(189)
            page.click('#photos')
            page.click('[data-key="pchelsea"]')
            count(5200)
            page.wait_for_timeout(300)
            page.screenshot(path=str(OUT/'board.png'))
            doc=json.loads(save('json'))
            self.assertEqual(doc,json.loads((OUT/'stage3/chelsea.json').read_text('utf8')))
            svg=save('svg').decode()
            self.assertNotIn('<image',svg)
            self.assertEqual(bake(svg),(OUT/'stage3/chelsea.png').read_bytes())
            png=Image.open(io.BytesIO(save('png'))).convert('RGB').resize((256,256),Image.Resampling.BOX)
            err=np.abs(np.asarray(png,dtype=float)-np.asarray(Image.open(OUT/'stage3/chelsea.png').convert('RGB'))).mean()
            print('Browser PNG vs SVG MAE',err)
            self.assertLess(err,1.5)
            page.click('#rerun')
            count(1579)
            self.assertEqual(json.loads(save('json')),json.loads((OUT/'stage2/chelsea.json').read_text('utf8')))
            page.click('#undo')
            count(5200)
            page.click('#new')
            count(0)
            page.set_input_files('#jsonFile',str(OUT/'stage3/chelsea.json'))
            count(5200)
            page.locator('#list').evaluate('(el)=>el.scrollTop=el.scrollHeight')
            page.click('.stroke[data-index="5199"]')
            page.click('#remove')
            count(5199)
            page.click('#undo')
            count(5200)
            page.select_option('#speed',label='8×')
            page.click('#play')
            page.wait_for_function("document.querySelector('#counter').textContent!=='5200 / 5200 笔'")
            page.wait_for_function("document.querySelector('#counter').textContent==='5200 / 5200 笔'")
            page.set_input_files('#imageFile',str(OUT/'inputs/coffee.png'))
            page.wait_for_function("document.getElementById('input').src.startsWith('blob:')")
            self.assertEqual(json.loads(save('json')),json.loads((OUT/'stage3/coffee.json').read_text('utf8')))
            self.assertFalse(errors,errors)
            browser.close()

if __name__=='__main__':unittest.main(verbosity=2)
