from playwright.sync_api import sync_playwright
from pathlib import Path
from tempfile import TemporaryDirectory
import json

def check():
    with sync_playwright() as driver, TemporaryDirectory() as temp:
        browser=driver.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=1400,height=880))
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_default_timeout(10000)
        page.goto('http://127.0.0.1:8765')
        page.wait_for_function('document.querySelector("#list").children.length>24')
        page.screenshot(path='results/color/board.png')
        page.click('#lines')
        page.click('[data-key="001"]')
        def count(n):
            page.wait_for_function(f'document.querySelector("#count").textContent==="{n}"')
        def export(ext):
            page.click('#export')
            with page.expect_download() as dl:
                page.click(f'[data-save="{ext}"]')
            path=Path(temp)/('sample.'+ext)
            dl.value.save_as(path)
            assert path.stat().st_size>100
            return path
        count(5)
        page.click('#prev')
        assert page.inner_text('#counter')=='4 / 5 笔'
        page.click('#next')
        page.click('#play')
        page.wait_for_timeout(260)
        assert page.inner_text('#counter')=='1 / 5 笔'
        page.click('#play')
        page.click('#new')
        count(0)
        r=page.locator('canvas').bounding_box()
        x,y=r['x']+50,r['y']+50
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+100,y+100,steps=15)
        page.mouse.up()
        count(1)
        page.click('#select')
        page.mouse.click(x+50,y+50)
        assert page.is_enabled('#remove')
        page.locator('.swatch').nth(1).click()
        saved=export('json')
        assert json.loads(saved.read_text())['strokes'][0]['color']=='#5447ed'
        page.click('#split')
        page.mouse.click(x+50,y+50)
        count(2)
        page.click('#down')
        page.click('#up')
        page.click('#join')
        count(1)
        page.click('#reverse')
        reversed_points=json.loads(export('json').read_text())['strokes'][0]['points']
        assert reversed_points[0][0]>reversed_points[-1][0]
        page.click('#erase')
        page.mouse.click(x+50,y+50)
        count(0)
        page.click('#undo')
        count(1)
        page.click('#redo')
        count(0)
        page.set_input_files('#jsonFile',saved)
        count(1)
        page.set_input_files('#imageFile','data/val/003.png')
        count(6)
        assert json.loads(export('json').read_text())==json.loads(Path('results/003.json').read_text())
        export('png')
        export('svg')
        page.click('[data-key="004"]')
        count(7)
        page.set_viewport_size(dict(width=390,height=844))
        page.wait_for_timeout(200)
        assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
        assert not errors,errors
        print('Browser OK: inference, playback, steps, pen, selection, recolor, split, reorder, join, reverse, eraser, history, reopen, upload, exports, narrow viewport')
        browser.close()
if __name__=='__main__':check()
