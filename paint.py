"""第二版操作协议。所有渐变均使用画布坐标。"""
import math

FILLS=('fill','linear','radial')
GRADS=('gradient','linear','radial')

def axis(s):
    if 'axis' in s:
        return s['axis']
    pts=s['points']
    x,y=zip(*pts)
    left,top,right,bottom=min(x),min(y),max(x),max(y)
    if s['tool']=='radial':
        cx,cy=(left+right)/2,(top+bottom)/2
        return [cx,cy,cx+max(right-left,bottom-top,1)/2,cy]
    if s['tool']=='gradient' and math.dist(pts[0],pts[-1])>=.1:
        (left,top),(right,bottom)=pts[0],pts[-1]
    if math.hypot(right-left,bottom-top)<.1:right=left+1
    angle=math.radians(s.get('angle',0))
    cx,cy=(left+right)/2,(top+bottom)/2
    dx,dy=right-cx,bottom-cy
    a=dx*math.cos(angle)-dy*math.sin(angle)
    b=dx*math.sin(angle)+dy*math.cos(angle)
    return [cx-a,cy-b,cx+a,cy+b]

def to_svg(doc,labels=False):
    defs,body=[],[]
    for i,s in enumerate(doc['strokes']):
        tool=s['tool']
        fill=tool in FILLS
        pts=s['points']
        d='M'+' L'.join(f'{x} {y}' for x,y in (pts if len(pts)>1 else pts*2))
        if fill: d+='Z'
        opacity=s.get('opacity',1)
        color=s['color']
        if tool=='air':
            (x,y),(u,v)=pts
            a,b=u-x,v-y
            ratio=s['width']/(2*max(.01,math.hypot(a,b)))
            defs.append(f'<radialGradient id="g{i}"><stop offset="{s["core"]}" stop-color="{color}"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></radialGradient>')
            body.append(f'<circle cx="0" cy="0" r="1" transform="matrix({a:.4f} {b:.4f} {-b*ratio:.4f} {a*ratio:.4f} {x} {y})" fill="url(#g{i})" opacity="{opacity}"/>')
            continue
        if labels:
            # 标记图仅用于监督，红色通道用于区分邻接操作。
            color='#%02x%02x%02x'%((i*137+61)%256,255*(tool=='radial'),255*(tool in GRADS))
            opacity=1
        elif tool in GRADS:
            x,y,u,v=axis(s)
            if tool=='radial':
                tag='radialGradient'
                attr=f'cx="{x}" cy="{y}" r="{max(.01,math.hypot(u-x,v-y))}"'
            else:
                tag='linearGradient'
                attr=f'x1="{x}" y1="{y}" x2="{u}" y2="{v}"'
            defs.append(f'<{tag} id="g{i}" gradientUnits="userSpaceOnUse" {attr}><stop stop-color="{color}"/><stop offset="1" stop-color="{s["color2"]}"/></{tag}>')
            color=f'url(#g{i})'
        if fill:
            body.append(f'<path d="{d}" fill="{color}" opacity="{opacity}"/>')
        else:
            cap='square' if tool=='marker' else 'round'
            passes=[(k/8,.13) for k in range(8,0,-1)] if tool=='soft' and not labels else [(1,1)]
            for factor,alpha in passes:
                body.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{s["width"]*factor}" stroke-linecap="{cap}" stroke-linejoin="round" opacity="{opacity*alpha}"/>')
    size=doc.get('size',256)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}"><defs>'+''.join(defs)+'</defs>'+''.join(body)+'</svg>'
