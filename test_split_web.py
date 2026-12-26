"""在实际画板中，固定同一张输入、缩放和笔数，切换两个阶段并检查重放。"""
import io,json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/split'

def test_web():
    with sync_playwright() as p, TemporaryDirectory() as tmp:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1480,height=980))
        page.set_default_timeout(150000)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8765/')
        def count(n):
            page.wait_for_function(f"document.querySelector('#count').textContent==='{n}' && !document.body.classList.contains('busy')")
        def export(ext):
            with page.expect_download() as dl:
                page.click('#export')
                page.click(f'[data-save="{ext}"]')
            path=Path(tmp)/('sample.'+ext)
            dl.value.save_as(path)
            return path.read_bytes()
        def switch(stage,n):
            with page.expect_response(lambda r:'/predict?' in r.url and r.request.method=='POST') as res:
                page.click('#stage'+str(stage))
            assert res.value.status==200
            count(n)
            assert page.locator('#stage'+str(stage)).evaluate("e=>e.classList.contains('active')")
            print('Browser',stage,n,flush=True)
        count(189)
        key='fur_0811'
        page.select_option('#mode','split')
        page.set_input_files('#imageFile',str(ROOT/'results/hd/inputs'/(key+'.png')))
        count(5200)
        initial=json.loads(export('json'))
        assert initial['size']==1024 and initial['engine']=='split'
        assert page.inner_text('#resolution')=='1024 × 1024'
        page.click('#larger')
        page.click('#larger')
        switch(6,5200)
        assert json.loads(export('json'))['engine']=='world'
        switch(7,5200)
        assert json.loads(export('json'))['engine']=='joint'
        switch(8,5200)
        assert page.inner_text('#fit')=='4×'
        assert json.loads(export('json'))==initial
        page.screenshot(path=str(OUT/'zoom.png'))
        page.click('#fit')
        page.select_option('#budget','21000')
        switch(8,21000)
        page.wait_for_timeout(250)
        page.screenshot(path=str(OUT/'board.png'))
        saved=json.loads(export('json'))
        assert saved['size']==1024 and saved['engine']=='split' and len(saved['strokes'])==21000
        svg=export('svg')
        assert svg.count(b'<radialGradient')==20999 and b'<image' not in svg
        img=Image.open(io.BytesIO(export('png'))).convert('RGB')
        assert img.size==(1024,1024)
        assert saved==json.loads((OUT/'21000'/(key+'.json')).read_text('utf8'))
        ref=Image.open(OUT/'21000'/(key+'.png')).convert('RGB')
        err=np.abs(np.array(ref,dtype=float)-np.array(img)).mean()
        print('Browser vs saved benchmark PNG MAE',err)
        assert err<3.5
        page.click('#undo');count(5200)
        page.click('#redo');count(21000)
        page.click('#new');count(0)
        page.set_input_files('#jsonFile',dict(name='split.json',mimeType='application/json',buffer=json.dumps(saved).encode()))
        count(21000)
        page.select_option('#speed',label='8×')
        page.click('#play')
        page.wait_for_function("document.querySelector('#counter').textContent!=='21000 / 21000 笔'")
        page.wait_for_function("document.querySelector('#counter').textContent==='21000 / 21000 笔'")
        page.set_viewport_size(dict(width=390,height=844))
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        assert not errors,errors
        print('OK: split inference, matched budgets, stages VI/VII/VIII, zoom, export, undo/redo, reopen and playback.')
        browser.close()
if __name__=='__main__':test_web()
