"""连续软笔渲染与可见笔色求解。坐标均为 1024 画布像素。"""
import math
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

N=1024

@njit(cache=True)
def footprints(shapes):
    # 每行存放中心坐标、长轴向量、短半径、实心比例。
    n=len(shapes)
    offsets=np.zeros(n+1,np.int64)
    size=0
    for i in range(n):
        x,y,dx,dy,r,core=shapes[i]
        size+=int((math.hypot(dx,dy)+2)*(r+2)*4)
    at=np.empty(size,np.int32)
    alpha=np.empty(size,np.float32)
    j=0
    for i in range(n):
        x,y,dx,dy,r,core=shapes[i]
        rr=dx*dx+dy*dy
        wd=math.sqrt(dx*dx+dy*dy*r*r/rr)
        ht=math.sqrt(dy*dy+dx*dx*r*r/rr)
        for v in range(max(0,int(y-ht)),min(N,int(y+ht)+1)):
            py=v+.5-y
            for u in range(max(0,int(x-wd)),min(N,int(x+wd)+1)):
                px=u+.5-x
                a=(px*dx+py*dy)/rr
                b=(py*dx-px*dy)/(r*math.sqrt(rr))
                q=a*a+b*b
                if q>=1:continue
                at[j]=v*N+u
                alpha[j]=min(1.,(1-math.sqrt(q))/(1-core))
                j+=1
        offsets[i+1]=j
    return offsets,at[:j],alpha[:j]

@njit(cache=True)
def solve(image,canvas,colors,offsets,at,alpha,iters):
    # 颜色对合成结果的实际影响 = 本笔透明度 × 所有后笔透射率。
    trans=np.ones(N*N,np.float32)
    weights=np.empty_like(alpha)
    for i in range(len(colors)-1,-1,-1):
        for j in range(offsets[i],offsets[i+1]):
            p=at[j]
            weights[j]=alpha[j]*trans[p]
            trans[p]*=1-alpha[j]
    for p in range(N*N):
        for c in range(3):
            canvas[p,c]*=trans[p]
    for i in range(len(colors)):
        for j in range(offsets[i],offsets[i+1]):
            p=at[j]
            for c in range(3):canvas[p,c]+=weights[j]*colors[i,c]
    for epoch in range(iters):
        for k in range(len(colors)):
            i=k if epoch%2==0 else len(colors)-k-1
            denom=.045
            dr=dg=db=0.
            for j in range(offsets[i],offsets[i+1]):
                p=at[j]
                w=weights[j]
                denom+=w*w
                dr+=w*(image[p,0]-canvas[p,0])
                dg+=w*(image[p,1]-canvas[p,1])
                db+=w*(image[p,2]-canvas[p,2])
            dr=max(-colors[i,0],min(255-colors[i,0],dr/denom))
            dg=max(-colors[i,1],min(255-colors[i,1],dg/denom))
            db=max(-colors[i,2],min(255-colors[i,2],db/denom))
            colors[i,0]+=dr
            colors[i,1]+=dg
            colors[i,2]+=db
            for j in range(offsets[i],offsets[i+1]):
                p=at[j]
                w=weights[j]
                canvas[p,0]+=w*dr
                canvas[p,1]+=w*dg
                canvas[p,2]+=w*db

@njit(cache=True)
def maxima(order,limit,radius):
    out=np.empty(limit,np.int64)
    blocked=np.zeros((N,N),np.uint8)
    filled=0
    for p in order:
        y,x=p//N,p%N
        if blocked[y,x]:continue
        out[filled]=p
        filled+=1
        if filled>=limit:break
        for j in range(max(0,y-radius),min(N,y+radius+1)):
            for i in range(max(0,x-radius),min(N,x+radius+1)):
                if (i-x)**2+(j-y)**2<=radius**2:blocked[j,i]=1
    return out[:filled]

def locations(score,count,spacing):
    flat=score.ravel()
    # 只对强响应位置排序。
    k=min(flat.size-1,max(280000,count*40))
    indices=np.argpartition(flat,-k)[-k:]
    order=indices[np.argsort(-flat[indices])]
    pts=maxima(order,count,spacing)
    while len(pts)<count and spacing>0:
        spacing-=1
        pts=maxima(order,count,spacing)
    return pts//N,pts%N

def solve_brushes(rgb,field,budget):
    source=np.ascontiguousarray(rgb,dtype='float32')
    bg=np.rint(source.mean((0,1)))
    canvas=np.full_like(source,bg)
    parts=[];pigments=[]
    def apply(shape,col,loops):
        shape=shape.round(2).astype('float32')
        col=col.astype('float32')
        solve(source.reshape(-1,3),canvas.reshape(-1,3),col,*footprints(shape),loops)
        parts.append(shape);pigments.append(col)
    # 错列大笔铺底，先覆盖渐变和大片明暗。其余预算按模型预测及剩余误差分配。
    pitch=32 if budget<9000 else 19
    y,x=np.mgrid[0:N+pitch:pitch,0:N+pitch:pitch]
    x=x+(y//pitch%2)*pitch/2-pitch/4
    x,y=x.ravel().clip(0,N-1),y.ravel().clip(0,N-1)
    base=np.column_stack((x+.5,y+.5,np.tile([1.92*pitch,0,1.92*pitch,.04],(len(x),1))))
    apply(base,source[y.astype(int),x.astype(int)],3)
    remaining=budget-len(x)
    schedule=[(18,.048),(11,.078),(7,.12),(4.5,.17),(3.25,.20),(2.15,.215),(1.45,.169)]
    if budget<9000:schedule=[(26,.18),(16,.22),(9,.25),(5,.23),(2.8,.12)]
    total=0
    for stage,(radius,fraction) in enumerate(schedule):
        count=round(fraction*remaining) if stage+1<len(schedule) else remaining-total
        total+=count
        residual=source-canvas
        energy=(residual*residual).mean(2)
        # 选择能被同一笔共同修正的、符号一致的残差，避免在噪声上堆积斑点。
        meanerr=residual.mean(2)
        coherent=gaussian_filter(meanerr,max(.4,.32*radius))**2
        local=gaussian_filter(energy,6)
        score=(coherent+.09*energy+.04*local)/np.power(42+local,.51)
        score*=.78+.62*field[0]+.32*field[9]
        y,x=locations(score,count,max(1,int(radius*.96)))
        # 两个尺度的无向切线。沿轮廓加长，强边缘处收窄，低频区域增大羽化范围。
        fine=min(1,3/radius)
        u=fine*field[1,y,x]+(1-fine)*field[12,y,x]-.5
        v=fine*field[2,y,x]+(1-fine)*field[13,y,x]-.5
        theta=.5*np.arctan2(v,u)
        strength=np.clip(np.hypot(u,v)*2,0,1)
        soft=field[15,y,x]
        major=radius*(1+.8*strength+.15*soft)
        minor=np.maximum(.86,radius*(1-.63*strength+.10*soft))
        core=.02+.17*strength*(1-soft)
        shape=np.stack([x+.5,y+.5,major*np.cos(theta),major*np.sin(theta),minor,core],1)
        apply(shape,source[y,x],2)
    shapes=np.concatenate(parts)
    cols=np.concatenate(pigments)
    canvas[:]=bg
    solve(source.reshape(-1,3),canvas.reshape(-1,3),cols,*footprints(shapes),4)
    return bg,shapes,cols,canvas
