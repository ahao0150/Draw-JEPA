"""为其余的旧人像补齐尽可能高分辨率的版本。"""
from hd_data import *
if __name__=='__main__':
    old=json.loads((PREV/'index.json').read_text())
    refresh=[(r['id'],r['url']) for r in old if r['split']=='train']
    random.Random(218).shuffle(refresh)
    todo=[(k,v.replace('450x550','original')) for k,v in refresh[240:] if k.startswith('face')]
    with ThreadPoolExecutor(6) as pool,(BASE/'more.jsonl').open('w') as stream:
        for i,r in enumerate(pool.map(fetch,todo)):
            if r:print(json.dumps(r),file=stream,flush=True)
            if i%50==0:print(i,len(todo),flush=True)
