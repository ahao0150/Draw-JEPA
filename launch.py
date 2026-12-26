"""复用已经启动的本地画板。"""
import webbrowser
from urllib.request import urlopen
import subprocess
import sys
from pathlib import Path

if __name__=='__main__':
    url='http://127.0.0.1:8765/'
    try:
        with urlopen(url,timeout=2) as r:
            active='笔序 · 智能画板' in r.read().decode('utf8')
    except OSError:
        active=False
    if active:
        webbrowser.open(url)
    else:
        sys.exit(subprocess.call([sys.executable,str(Path(__file__).with_name('app.py')),'--open']))
