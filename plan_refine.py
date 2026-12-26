"""固定已选笔数，按最终画布的可见误差修正位置、角度、长短轴与羽化。"""
import math
import numpy as np
from numba import njit
from hd_brush import footprints,solve,N

@njit(cache=True)
def normal_step(h,g):
    # 阻尼高斯牛顿步；尺寸不足时提高正则使其保持稳定。
    damp=.041*(h[0,0]+h[1,1])+.18
    for k in range(6):
        h[k,k]=h[k,k]*1.12+damp
        for i in range(k):
            h[i,k]=h[k,i]
    for k in range(6):
        for i in range(k+1,6):
            r=h[i,k]/h[k,k]
            for j in range(k+1,6):
                h[i,j]-=r*h[k,j]
            g[i]-=r*g[k]
    for k in range(5,-1,-1):
        for j in range(k+1,6):g[k]-=h[k,j]*g[j]
        g[k]/=h[k,k]

@njit(cache=True)
def geometry(ref,bg,canvas,shapes,colors,first,offsets,at,alpha,rate):
    # 记录每个笔触落下前的底色以及它到最后的透射率。
    under=np.empty((at.size,3),np.float32)
    acc=bg.copy()
    for i in range(len(shapes)):
        for j in range(offsets[i],offsets[i+1]):
            p=at[j]
            w=alpha[j]
            for c in range(3):
                under[j,c]=colors[i,c]-acc[p,c]
                acc[p,c]+=w*under[j,c]
    vis=np.ones(N*N,np.float32)
    h=np.empty((6,6),np.float64)
    g=np.empty(6,np.float64)
    jac=np.empty(6,np.float64)
    for i in range(len(shapes)-1,first-1,-1):
        x,y,dx,dy,b,core=shapes[i]
        a=math.sqrt(dx*dx+dy*dy)
        ux,uy=dx/a,dy/a
        h[:]=0.
        g[:]=0.
        for j in range(offsets[i],offsets[i+1]):
            p=at[j]
            t=vis[p]
            vis[p]*=1-alpha[j]
            if t<.015 or alpha[j]>=.999:continue
            rx=p%N+.5-x
            ry=p//N+.5-y
            u=(rx*ux+ry*uy)/a
            v=(ry*ux-rx*uy)/b
            length=math.sqrt(u*u+v*v)
            factor=t/(max(.01,length)*(1-core))
            jac[0]=u
            jac[1]=v
            jac[2]=u*u
            jac[3]=v*v
            jac[4]=u*v*(1-b*b/(a*a))
            jac[5]=length*(1-length)/(1-core)
            dot=norm=0.
            for c in range(3):
                diff=under[j,c]*factor
                dot+=(ref[p,c]-canvas[p,c])*diff
                norm+=diff*diff
            for k in range(6):
                g[k]+=jac[k]*dot
                for m in range(k+1):h[k,m]+=jac[k]*jac[m]*norm
        normal_step(h,g)
        mag=max(1.,abs(g[0])/.24,abs(g[1])/.24,abs(g[2])/.28,abs(g[3])/.28,abs(g[4])/.42,abs(g[5])/.22)
        s=rate/mag
        shapes[i,0]=max(.25,min(1023.75,x+s*(g[0]*dx-g[1]*uy*b)))
        shapes[i,1]=max(.25,min(1023.75,y+s*(g[0]*dy+g[1]*ux*b)))
        angle=s*g[4]*b/a
        major=max(1.05,min(94.,a*(1+s*g[2])))
        minor=max(.78,min(major,b*(1+s*g[3])))
        shapes[i,2]=major*(ux*math.cos(angle)-uy*math.sin(angle))
        shapes[i,3]=major*(uy*math.cos(angle)+ux*math.sin(angle))
        shapes[i,4]=minor
        shapes[i,5]=max(.02,min(.84,core+s*g[5]))

def refine(ref,bg,shapes,cols,first,iterations):
    target=ref.reshape(-1,3)
    canvas=bg.copy().reshape(-1,3)
    base=bg.reshape(-1,3)
    for k in range(iterations+1):
        raster=footprints(shapes)
        canvas[:]=base
        solve(target,canvas,cols,*raster,4 if k==iterations else 2)
        if k<iterations:
            geometry(target,base,canvas,shapes,cols,first,*raster,.78 if k<iterations-1 else .52)
            np.round(shapes,2,out=shapes)
        del raster
    return canvas.reshape(ref.shape)
