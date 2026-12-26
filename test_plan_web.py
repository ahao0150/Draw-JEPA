import io,json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from playwright.sync_api import sync_playwright

OUT=Path(__file__).resolve().parent/'results/plan'
def test_web():
    with sync_playwright() as driver,TemporaryDirectory() as tmp:
        browser=driver.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1480,height=980))
        page.set_default_timeout(80000)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8765/')
        def count(n):
            page.wait_for_function(f"document.getElementById('count').textContent==='{n}' && !document.body.classList.contains('busy')")
        def export(ext):
            with page.expect_download() as dl:
                page.click('#export')
                page.click(f'[data-save="{ext}"]')
            target=Path(tmp)/('image.'+ext)
            dl.value.save_as(target)
            return target.read_bytes()
        def switch(i,n):
            with page.expect_response(lambda r:'/predict?' in r.url and r.request.method=='POST') as req:
                page.click('#stage'+str(i))
            assert req.value.status==200
            count(n)
            assert page.locator('#stage'+str(i)).evaluate("e=>e.classList.contains('active')")
            assert page.inner_text('#resolution')=='1024 × 1024'
            print('browser',i,n,flush=True)
        count(189)
        key='fur_0811'
        page.select_option('#mode','plan')
        page.set_input_files('#imageFile',str(OUT.parent/'hd/inputs'/(key+'.png')))
        count(5200)
        initial=json.loads(export('json'))
        assert initial['engine']=='plan'
        page.click('#larger')
        page.click('#larger')
        for i in [3,4,5]:
            switch(i,5200)
            assert page.inner_text('#fit')=='4×'
            saved=json.loads(export('json'))
            assert len(saved['strokes'])==5200
            if i==5:assert saved==initial
        page.screenshot(path=str(OUT/'board-zoom.png'))
        page.click('#fit')
        page.select_option('#budget','21000')
        switch(5,21000)
        page.wait_for_timeout(350)
        page.screenshot(path=str(OUT/'board.png'))
        saved=json.loads(export('json'))
        assert saved['size']==1024 and len(saved['strokes'])==21000
        png=Image.open(io.BytesIO(export('png'))).convert('RGB')
        assert png.size==(1024,1024)
        svg=export('svg')
        assert b'<image' not in svg and svg.count(b'<radialGradient')==20999
        reference=OUT/'fifth/21000'/(key+'.png')
        if reference.exists():
            ref=np.asarray(Image.open(reference).convert('RGB'),dtype=float)
            print('Canvas/resvg MAE',np.abs(ref-np.asarray(png)).mean())
            assert np.abs(ref-np.asarray(png)).mean()<3.5
        page.click('#undo')
        count(5200)
        page.click('#redo')
        count(21000)
        page.click('#new')
        count(0)
        page.set_input_files('#jsonFile',dict(name='reopen.json',mimeType='application/json',buffer=json.dumps(saved).encode()))
        count(21000)
        page.select_option('#speed',label='8×')
        page.click('#play')
        page.wait_for_function("document.querySelector('#counter').textContent!=='21000 / 21000 笔'")
        page.wait_for_function("document.querySelector('#counter').textContent==='21000 / 21000 笔'")
        assert not errors,errors
        print('OK: same source, 3 engines, both budgets, 4x zoom, history, JSON/SVG/PNG, reopen and playback')
        browser.close()

if __name__=='__main__':test_web()
