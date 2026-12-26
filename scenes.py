"""程序化矢量插画，先生成操作，再由独立 SVG 渲染器烘焙。"""
import random
from math import sin,cos,pi
from board import ROOT,bake,dump
from paint import to_svg

PALETTES=[
 '33256a fa8194 ffd597 ffecd2 a75c92 60397a 241d50 ffba86',
 '164780 60d9df fff3bc fffff1 529ba8 25677c 10344f 90ede2',
 '0b103e 493e9c ec8bba fff1be 61429a 322d72 121638 86e5ef',
 'bc4465 ff9655 ffd880 fffac7 d55c43 894153 432c4a ffbf72',
 '1b3563 2c9797 95ead2 fff4bf 408385 1c5966 10364b ffeeac',
 '4952ae cb8edf fcc7b2 fffbe0 a367b4 554387 302050 ffa9cf',
 '082555 20589b 45e5e1 fbfac4 266ba4 15457f 0b1c45 80fcf4',
 '401757 ab4068 ffad64 ffeabb a74659 662f5e 2b183e ffe096']
NAMES=['山湖','星港','风沙','行星','花圃','海底','松林','热气球','远航','天文台']
def scene(seed,mode,palette):
    rng=random.Random(seed)
    r=rng.uniform
    pick=rng.choice
    a,b,c,light,d,e,f,g=['#'+s for s in PALETTES[palette].split()]
    ops=[]
    def draw(points,color,to=None,axis=None,rad=False,w=0,alpha=1):
        tool=('gradient' if to else 'pen') if w else ('radial' if rad else 'linear' if to else 'fill')
        op=dict(tool=tool,color=color,width=round(w,2) or 1,points=[[round(x,2),round(y,2)] for x,y in points])
        if to: op.update(color2=to,axis=[round(t,2) for t in axis])
        if alpha!=1: op['opacity']=round(alpha,2)
        ops.append(op)
    def box(x,y,u,v,*args,**kw):
        draw([(x,y),(u,y),(u,v),(x,v)],*args,**kw)
    def oval(x,y,rx,ry,*args,angle=0,**kw):
        n=max(12,min(72,int(rx+ry)))
        draw([(x+rx*cos(t)*cos(angle)-ry*sin(t)*sin(angle),y+rx*cos(t)*sin(angle)+ry*sin(t)*cos(angle))
              for t in (2*pi*i/n for i in range(n))],*args,**kw)
    def sphere(x,y,s,hi,lo):
        oval(x,y,s,s,hi,lo,[x-.34*s,y-.4*s,x+.88*s,y-.4*s],True)
    def stars(n,limit):
        for _ in range(n):
            x,y,s=r(2,254),r(2,limit),r(.55,1.55)
            if rng.random()<.16:
                draw([(x,y-s*4),(x+s*.68,y-s*.68),(x+s*2.6,y),(x+s*.68,y+s*.68),(x,y+s*4),(x-s*.68,y+s*.68),(x-s*2.6,y),(x-s*.68,y-s*.68)],light)
            else: oval(x,y,s,s,light,alpha=r(.5,1))
    def hill(y,h,hi,lo,rough=0):
        t=r(0,6.28)
        pts=[(x,y+h*(sin(x/47+t)+.28*cos(x/19+t))+r(-rough,rough)) for x in range(0,257,8)]
        draw(pts+[(256,256),(0,256)],hi,lo,[0,y-h,0,y+h+50])
    def pine(x,y,s,col):
        draw([(x,y),(x,y-s)],col,w=max(.8,s*.05))
        for k in range(3):
            z=y-s+k*s*.21
            draw([(x,z),(x+s*(.15+k*.04),z+s*.4),(x-s*(.15+k*.04),z+s*.4)],col)
    def ship(x,y,s):
        draw([(x-s,y),(x+s,y),(x+.63*s,y+.26*s),(x-.68*s,y+.26*s)],f)
        draw([(x,y),(x,y-s*1.52)],f,w=1.6)
        draw([(x-.06*s,y-1.43*s),(x-.9*s,y-3),(x-.06*s,y-3)],light,g,[x-s,y,x,y])
        draw([(x+.07*s,y-1.13*s),(x+.68*s,y-3),(x+.07*s,y-3)],c,d,[x,y-s,x+.3*s,y])
    def balloon(x,y,s):
        draw([(x-s*.27,y+s),(x-s*.14,y+s*1.47),(x+s*.14,y+s*1.47),(x+s*.27,y+s)],f,w=1)
        box(x-s*.18,y+s*1.36,x+s*.18,y+s*1.64,e)
        for factor,col,col2 in [(1,g,d),(.74,light,c),(.42,b,e)]:
            oval(x,y,s*factor,s*1.1,col,col2,[x-.4*s,y-.6*s,x+.6*s,y+.65*s])
        box(x-s*.23,y+s,x+s*.23,y+s*1.16,f)
    def city(y):
        for j in range(2):
            x=-3
            while x<256:
                w=r(12,31)
                top=y-r(24,100-j*26)
                box(x,top,x+w,y,[d,e][j],[e,f][j],[x,top,x,y])
                if rng.random()<.45: draw([(x+w/2,top),(x+w/2,top-r(5,18))],e,w=1.4)
                for _ in range(rng.randint(2,6)):
                    u=x+pick([.24,.64])*w
                    v=top+int(r(1,max(2,(y-top)/8)))*7
                    box(u,v,u+3,v+3,pick([light,g,b]),alpha=.83)
                x+=w+r(-2,3)
    def water(y):
        box(0,y,256,256,b,f,[0,y,0,256])
        for j in range(32):
            u,v=r(0,255),r(y+2,244)
            draw([(u,v),(u+r(4,29),v)],pick([g,c,e,light]),w=r(.6,2),alpha=r(.2,.66))
    def planet(x,y,s):
        sphere(x,y,s,light,d)
        for i in range(5):
            dx,dy=r(-.55,.55)*s,r(-.55,.55)*s
            rad=r(.04,.16)*s
            oval(x+dx,y+dy,rad,rad,e,alpha=.25)
        t=[i*pi/40 for i in range(41)]
        draw([(x+1.45*s*cos(i),y+.42*s*sin(i)-.35*s*cos(i)) for i in t],g,light,[x-s,y,x+s,y],w=s*.12)
    def flower(x,y,s):
        draw([(x-3,256),(x+4,y+28),(x,y)],e,f,[x,y,x,256],w=3)
        oval(x-9,y+32,15,5,g,e,[x-22,y+24,x+3,y+38],angle=.55)
        col=pick([b,g,c,light])
        for j in range(8):
            t=j*pi/4
            oval(x+cos(t)*s*.63,y+sin(t)*s*.63,s*.56,s*.29,light,col,[x+cos(t)*s,y+sin(t)*s,x,y],angle=t)
        sphere(x,y,s*.41,c,e)
    box(0,0,256,256,a,c,[r(-40,40),0,0,175])
    if mode in (3,5,9):
        box(0,0,256,256,b,a,[85,90,265,90],True)
    stars(60 if mode in (3,9) else 28,242 if mode in (3,5) else 126)
    x,y,s=r(42,214),r(46,97),r(19,44)
    if mode not in (3,5,9):
        oval(x,y,s*1.26,s*1.26,light,alpha=.16)
        sphere(x,y,s,light,c)
        for _ in range(5):
            u,v=r(0,256),r(42,119)
            oval(u,v,r(14,48),r(1.6,4),light,alpha=.32)
    if mode==3:
        planet(r(104,156),r(94,145),r(52,77))
        sphere(45,43,17,g,e)
        sphere(200,203,25,c,d)
        hill(248,18,e,f)
    elif mode==5:
        for _ in range(6):
            u,v,s=r(17,235),r(35,191),r(8,26)
            draw([(u-s*.74,v),(u-s*1.5,v-s*.6),(u-s*1.5,v+s*.6)],g,d,[u-s,v,u-s*1.5,v])
            oval(u,v,s,s*.58,light,pick([d,b,c]),[u-s*.4,v-s*.3,u+s*.65,v],True)
            oval(u+s*.5,v-s*.1,s*.12,s*.12,f)
        for _ in range(23):
            u,s=r(0,256),r(20,78)
            oval(u,254,s*.13,s,pick([b,g,e]),f,[u,254-s,u,254],angle=r(-.36,.36))
        hill(243,8,e,f)
    elif mode==1:
        city(171)
        water(171)
        ship(r(42,207),r(187,220),r(14,27))
    else:
        if mode==9: planet(166,69,43)
        hill(127,25,d,b,7 if mode!=2 else 0)
        hill(150,19,e,d)
        if mode in (0,8):
            water(165)
            if mode==8: ship(148,205,38)
            else: ship(r(80,180),205,17)
            for j in range(5):
                x=r(0,66)
                pine(x,249,r(42,100),f)
            hill(254,12,f,a)
        elif mode==9:
            box(48,151,132,221,e,f,[48,150,132,220])
            oval(90,150,42,42,light,d,[57,115,110,165])
            box(48,150,132,195,d,f,[48,150,132,186])
            draw([(90,148),(125,106)],f,w=12)
            for x in (61,78,95,112): box(x,158,x+6,171,g)
            hill(204,12,f,a)
            for x in [10,24,213,225,245]: pine(x,228,r(45,80),f)
        else:
            hill(181,19,d,e)
            hill(214,19,e,f)
            if mode==2:
                for _ in range(8):
                    x,y=r(0,222),r(192,256)
                    draw([(x,y),(x+26,y-4),(x+35,y-3)],c,w=1,alpha=.5)
                for i in range(3):
                    x=60+i*22
                    draw([(x,90-i*6),(x+6,94-i*6),(x+13,88-i*6)],e,w=1.6)
            if mode==7:
                balloon(87,89,32)
                balloon(192,138,17)
            if mode==4:
                for j in range(6): flower(21+41*j,r(108,212),r(14,28))
            if mode in (6,7):
                for j in range(15): pine(r(0,256),r(214,249),r(23,92),f)
                hill(239,10,f,a)
    return dict(format='draw-jepa/2',size=256,strokes=ops)

def generate():
    for split,count in [('train',240),('val',10)]:
        out=ROOT/'data'/'color'/split
        out.mkdir(parents=True,exist_ok=True)
        rows=[]
        for i in range(count):
            mode=i%8 if split=='train' else [7,0,1,2,3,4,5,6,8,9][i]
            palette=(i//8)%8 if split=='train' else [0,1,2,3,5,4,6,7,3,2][i]
            seed=(12340 if split=='train' else 93100)+i
            doc=scene(seed,mode,palette)
            key=f'{i+1:03d}'
            svg=to_svg(doc)
            (out/(key+'.svg')).write_text(svg,'utf8')
            (out/(key+'.png')).write_bytes(bake(svg))
            dump(out/(key+'.json'),doc)
            rows.append(dict(id=key,name=NAMES[mode],seed=seed,strokes=len(doc['strokes'])))
        dump(out/'index.json',rows)
        print(split,len(rows),sum(r['strokes'] for r in rows))
if __name__=='__main__': generate()
