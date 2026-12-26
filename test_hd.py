import io,json,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
import numpy as np
from PIL import Image
from hd_cases import OUT,BASE,ROOT,cases
from hd_data import original

def inputs():
    rows=json.loads((BASE/'index.json').read_text())
    hist=json.loads((ROOT/'models/hd/training.json').read_text())
    assert hist['log'][-1]['step']==2400
    assert hist['config']['index']==hashlib.sha256((BASE/'index.json').read_bytes()).hexdigest()
    assert len(rows)==len({r['sha256'] for r in rows})==968
    assert all(min(r['size'])>=1024 for r in cases())
    assert not {r['id'] for r in cases()}&{r['id'] for r in json.loads((ROOT/'data/photo/index.json').read_text())}
    report=json.loads((OUT/'metrics.json').read_text())
    assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==value for path,value in report['hashes'].items())
    for r in report['images']:
        for tag in ['stage3','same','stage4']:
            p=OUT/tag/r['id']
            assert Image.open(p.with_suffix('.png')).size==(1024,1024)
            doc=json.loads(p.with_suffix('.json').read_text())
            assert len(doc['strokes'])==r[tag]['ops']
            assert doc['size']==(256 if tag=='stage3' else 1024)
    print('OK: manifest, training, weights, holdout, 24 renders')

def web():
    with sync_playwright() as driver, TemporaryDirectory() as temp:
        browser=driver.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1440,height=940))
        page.set_default_timeout(45000)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def count(n):
            page.wait_for_function(f"document.querySelector('#count').textContent==='{n}'")
        def save(ext):
            with page.expect_download() as dl:
                page.click('#export')
                page.click(f'[data-save="{ext}"]')
            file=Path(temp)/('drawing.'+ext)
            dl.value.save_as(file)
            return file
        page.goto('http://127.0.0.1:8765/')
        page.wait_for_function("!document.body.classList.contains('busy') && document.querySelector('#list').children.length>0")
        key='fur_0811'
        page.click('#hd')
        page.click('[data-key="h'+key+'"]')
        count(42000)
        page.wait_for_timeout(450)
        page.screenshot(path=str(OUT/'board.png'))
        page.click('#larger')
        page.click('#larger')
        assert page.inner_text('#fit')=='4×'
        page.screenshot(path=str(OUT/'zoom.png'))
        saved=save('json')
        doc=json.loads(saved.read_text())
        assert doc['size']==1024 and doc['engine']=='hd' and len(doc['strokes'])==42000
        ref=Image.open(OUT/'stage4'/(key+'.png')).convert('RGB')
        im=Image.open(save('png')).convert('RGB')
        err=np.abs(np.array(ref,dtype=float)-np.array(im)).mean()
        print('Canvas vs resvg MAE',err,'exact operations',doc==json.loads((OUT/'stage4'/(key+'.json')).read_text()))
        assert err<3
        svg=save('svg').read_text()
        assert '<image' not in svg and svg.count('<radialGradient')==41999 and 'width="1024"' in svg
        page.click('#rerun')
        count(5200)
        assert page.inner_text('#fit')=='4×'
        page.click('#undo')
        count(42000)
        page.click('#fit')
        page.click('#new')
        count(0)
        page.set_input_files('#jsonFile',saved)
        count(42000)
        page.locator('#list').evaluate('(el)=>el.scrollTop=el.scrollHeight')
        page.click('.stroke[data-index="41999"]')
        page.click('#remove')
        count(41999)
        page.click('#undo')
        count(42000)
        page.select_option('#speed',label='8×')
        page.click('#play')
        page.wait_for_function("document.querySelector('#counter').textContent!=='42000 / 42000 笔'")
        page.wait_for_function("document.querySelector('#counter').textContent==='42000 / 42000 笔'")
        page.click('#new')
        page.click('[data-brush="air"]')
        box=page.locator('canvas').bounding_box()
        page.mouse.move(box['x']+box['width']*.6,box['y']+box['height']*.6)
        page.mouse.down()
        page.mouse.move(box['x']+box['width']*.8,box['y']+box['height']*.75,steps=6)
        page.mouse.up()
        count(1)
        manual=json.loads(save('json').read_text())
        assert manual['size']==1024 and manual['strokes'][0]['points'][1][0]>800
        assert not errors,errors
        print('OK: GPU model, canvas, zoom, same input rerun, undo, JSON, SVG, PNG, edit last, playback and hand drawing')
        browser.close()
if __name__=='__main__':
    inputs(); web()
