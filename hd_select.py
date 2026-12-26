from hd_data import *
from PIL import ImageDraw
old=json.loads((PREV/'index.json').read_text())
oldids={r['id'] for r in old}
candidates=[json.loads(s) for name in ['candidates','more'] for s in (BASE/(name+'.jsonl')).read_text().splitlines()]
byid={r['id']:r for r in candidates}
def select():
    hashes=[int(r['fingerprint'],16) for r in old]
    extra=[]
    for r in candidates:
        if r['id'] in oldids:continue
        h=int(r['fingerprint'],16)
        if any((k^h).bit_count()<34 for k in hashes):continue
        hashes.append(h)
        extra.append(r)
    return extra
def contact(rows):
    for start in range(0,len(rows),240):
        im=Image.new('RGB',(1120,15*75),'#e8e8e8')
        d=ImageDraw.Draw(im)
        for i,r in enumerate(rows[start:start+240]):
            x,y=i%16*70,i//16*75
            with Image.open(BASE/'cache'/(r['id']+'.jpg')) as a:
                a.draft('RGB',(85,85));im.paste(a.convert('RGB').resize((70,59)),(x,y))
            d.text((x+2,y+59),str(i+start)+(' HD' if min(r['size'])>=1024 else ''),fill='#131328')
        im.save(BASE/f'contact{start}.jpg',quality=88)
if __name__=='__main__':
    rows=select();print(len(rows));contact(rows)

def freeze():
    skip={3,5,7,9,18,20,22,28,31,52,55,71,89,95,104,109,110,117,120,139,144,159,185,186,189,204,215,228,229,242,249,250,251,255,257,261,272,278,290,293,306,315,319,324,338,354,358,362,373,375,379}
    val={165,191,244,292,45,167,205,333}
    dev={61,181,235,322}
    rows=[]
    for r in old:
        if r['split']!='train':continue
        z=byid.get(r['id'])
        if z and (int(z['fingerprint'],16)^int(r['fingerprint'],16)).bit_count()<40:
            rows.append(dict(z,src='original',split='train',known=True))
        else:rows.append(dict(r,src='stage3',known=True,size=[320,320]))
    for i,r in enumerate(select()):
        if i not in skip:rows.append(dict(r,src='original',split='val' if i in val else 'dev' if i in dev else 'train',known=False))
    # 防止原图替换后引入跨集合近重复。
    final=[]
    for r in sorted(rows,key=lambda r:r['split']=='train'):
        if any((int(r['fingerprint'],16)^int(q['fingerprint'],16)).bit_count()<32 for q in final):continue
        final.append(r)
    for split in ('train','val','dev'):
        sub=[r for r in final if r['split']==split]
        print(split,len(sub),'native',sum(min(r['size'])>=1024 for r in sub),'new',sum(not r['known'] for r in sub),'portraits',sum(r['kind']=='face' for r in sub))
    assert all(min(r['size'])>=1024 for r in final if r['split']=='val')
    (BASE/'index.json').write_text(json.dumps(final,indent=1),'utf8')
