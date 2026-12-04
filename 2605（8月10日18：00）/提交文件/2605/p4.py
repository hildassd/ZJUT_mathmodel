import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'

import time,csv
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import multiprocessing as mp
import matplotlib.pyplot as plt

# 单位um
L=10.0
ra=0.03
ha=5.0
rb=0.20
gap=0.0018
tol=1e-9
va=np.pi*ra*ra*ha
vb=4*np.pi*rb**3/3
ca=1.05*va
cb=0.05*vb
NA=700
BM=6000
BB=14000
M=2000
MB=400
KP=200000
MU=5
CX=9.40                                      # 成本剪枝上界,超过即被纯A方案支配
cut=2*ra+gap+tol
mg=2*rb+gap+1e-6
sh=np.array([[i,j,k] for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)],float)
ag=np.array(sorted(set(list(range(0,540,40))+list(range(540,661))+[670,680,690,700])),int)

def sgd(p,q,PA,QA):
 u=q-p; v=QA-PA; w=p-PA
 a=u@u; b=v@u; c=np.einsum('ij,ij->i',v,v)
 d=w@u; e=np.einsum('ij,ij->i',w,v)
 D=a*c-b*b; sD=D.copy(); tD=D.copy()
 sN=b*e-c*d; tN=a*e-b*d
 z=D<1e-9*np.maximum(a*c,1.0)
 sN=np.where(z,0.0,sN); sD=np.where(z,1.0,sD); tN=np.where(z,e,tN); tD=np.where(z,c,tD)
 z=sN<0
 sN=np.where(z,0.0,sN); tN=np.where(z,e,tN); tD=np.where(z,c,tD)
 z=sN>sD
 sN=np.where(z,sD,sN); tN=np.where(z,e+b,tN); tD=np.where(z,c,tD)
 z=tN<0; g0=-d
 tN=np.where(z,0.0,tN)
 sN=np.where(z,np.where(g0<0,0.0,np.where(g0>a,sD,g0)),sN)
 sD=np.where(z,np.where((g0<0)|(g0>a),sD,a),sD)
 z=tN>tD; g1=-d+b
 tN=np.where(z,tD,tN)
 sN=np.where(z,np.where(g1<0,0.0,np.where(g1>a,sD,g1)),sN)
 sD=np.where(z,np.where((g1<0)|(g1>a),sD,a),sD)
 s=sN/np.where(np.abs(sD)<1e-12,1.0,sD)
 t=tN/np.where(np.abs(tD)<1e-12,1.0,tD)
 y=w+s[:,None]*u-t[:,None]*v
 return np.sqrt(np.einsum('ij,ij->i',y,y)),s,t

def cyd(a,b,c,d,s0,t0):
 u=b-a; v=d-c
 eu=u/np.linalg.norm(u); ev=v/np.linalg.norm(v)
 h=np.array([1.0,0,0]) if abs(eu[0])<0.9 else np.array([0,1.0,0])
 e1=np.cross(eu,h); e1=e1/np.linalg.norm(e1); e2=np.cross(eu,e1)
 h=np.array([1.0,0,0]) if abs(ev[0])<0.9 else np.array([0,1.0,0])
 f1=np.cross(ev,h); f1=f1/np.linalg.norm(f1); f2=np.cross(ev,f1)
 def fun(x):
  z=a+x[0]*u+x[2]*e1+x[3]*e2-(c+x[1]*v+x[4]*f1+x[5]*f2)
  return z@z
 def jac(x):
  z=2*(a+x[0]*u+x[2]*e1+x[3]*e2-(c+x[1]*v+x[4]*f1+x[5]*f2))
  return np.array([z@u,-z@v,z@e1,z@e2,-z@f1,-z@f2])
 def j1(x): return np.array([0,0,-2*x[2],-2*x[3],0,0],float)
 def j2(x): return np.array([0,0,0,0,-2*x[4],-2*x[5]],float)
 con=({'type':'ineq','fun':lambda x:ra*ra-x[2]*x[2]-x[3]*x[3],'jac':j1},
      {'type':'ineq','fun':lambda x:ra*ra-x[4]*x[4]-x[5]*x[5],'jac':j2})
 bd=((0,1),(0,1),(-ra,ra),(-ra,ra),(-ra,ra),(-ra,ra))
 z=minimize(fun,[s0,t0,0,0,0,0],jac=jac,method='SLSQP',bounds=bd,
            constraints=con,options={'ftol':1e-12,'maxiter':60})
 return np.sqrt(max(z.fun,0.0))

def fnd(pa,x):
 while pa[x]!=x: pa[x]=pa[pa[x]]; x=pa[x]
 return x

def uni(pa,x,y):
 x=fnd(pa,x); y=fnd(pa,y)
 if x!=y: pa[y]=x

def bpair(bc):
 tr=cKDTree(bc)
 pr=tr.query_pairs(2*rb+gap,output_type='ndarray')
 if len(pr)==0: return tr,np.zeros(0,int),np.zeros(0,int)
 return tr,np.minimum(pr[:,0],pr[:,1]),np.maximum(pr[:,0],pr[:,1])

# 一次随机场景直接给出整条90%可行边界所需的临界B数曲线
def scene(sd):
 g=np.random.default_rng(sd)
 cp=g.random((NA,3))*L
 zz=g.random(NA)*2-1; th=g.random(NA)*2*np.pi
 uu=np.c_[zz,np.sqrt(1-zz*zz)*np.cos(th),np.sqrt(1-zz*zz)*np.sin(th)]
 SP=[]; SQ=[]; rid=[]; lf=[]; rt=[]
 for k in range(NA):
  a0=cp[k]-ha/2*uu[k]; b0=cp[k]+ha/2*uu[k]; vv=b0-a0
  rx=ra*np.sqrt(max(0.0,1-uu[k,0]**2))
  for ss in sh:
   p=a0+ss*L; q=b0+ss*L
   x0=0.0; x1=1.0; ok=1
   for w in range(3):
    if abs(vv[w])<1e-12:
     if p[w]<0 or p[w]>L: ok=0; break
    else:
     xa=-p[w]/vv[w]; xb=(L-p[w])/vv[w]
     if xa>xb: xa,xb=xb,xa
     x0=max(x0,xa); x1=min(x1,xb)
     if x0>x1: ok=0; break
   if not ok or x1-x0<=1e-10: continue
   p0=p+x0*vv; q0=p+x1*vv
   SP.append(p0); SQ.append(q0); rid.append(k)
   lf.append(min(p0[0],q0[0])-rx<=gap+tol)
   rt.append(L-max(p0[0],q0[0])-rx<=gap+tol)
 SP=np.array(SP); SQ=np.array(SQ); rid=np.array(rid)
 lf=np.array(lf); rt=np.array(rt); nf=len(SP)

 ei=[]; ej=[]
 for i in range(1,nf):
  dd,s,t=sgd(SP[i],SQ[i],SP[:i],SQ[:i])
  o1=dd<=gap+tol
  inr=(s>1e-9)&(s<1-1e-9)&(t>1e-9)&(t<1-1e-9)
  o1=o1|((dd<=cut)&inr)
  for j in np.flatnonzero((~o1)&(dd<=cut)):   # 端部情形交SLSQP精确复核
   if cyd(SP[i],SQ[i],SP[j],SQ[j],s[j],t[j])<=gap+tol: o1[j]=True
  jj=np.flatnonzero(o1)
  if len(jj): ei.append(np.full(len(jj),i)); ej.append(jj)
 ei=np.concatenate(ei) if ei else np.zeros(0,int)
 ej=np.concatenate(ej) if ej else np.zeros(0,int)

 bc=g.random((BM,3))*L
 tr,b1,b2=bpair(bc)

 rr=ra+rb+gap; a1=[]; a2=[]
 for i in range(nf):
  p0=SP[i]; vv=SQ[i]-p0; ll=np.linalg.norm(vv)
  if ll<1e-12: continue
  e=vv/ll; nn=max(2,int(np.ceil(ll/(rr*0.85)))+1)
  ts=np.linspace(0,ll,nn); ds=ll/(nn-1)
  qr=np.sqrt(rr*rr+(ds/2)**2)+1e-9
  hit=tr.query_ball_point(p0+ts[:,None]*e,qr)
  ix=[x for h in hit for x in h]
  if not ix: continue
  ix=np.unique(np.array(ix,int))
  w=bc[ix]-p0; tt=w@e
  rd=np.sqrt(np.maximum(0.0,np.einsum('ij,ij->i',w,w)-tt*tt))
  dz=np.maximum(np.abs(tt-ll/2)-ll/2,0.0); dr=np.maximum(rd-ra,0.0)
  ix=ix[dz*dz+dr*dr<=(rb+gap)**2]
  if len(ix): a1.append(np.full(len(ix),i)); a2.append(ix)
 a1=np.concatenate(a1) if a1 else np.zeros(0,int)
 a2=np.concatenate(a2) if a2 else np.zeros(0,int)

 bl=bc[:,0]<=rb+gap; br=bc[:,0]>=L-rb-gap
 od=np.argsort(np.maximum(b1,b2)); b1=b1[od]; b2=b2[od]; bm=np.maximum(b1,b2)
 od=np.argsort(a2); a1=a1[od]; a2=a2[od]

 out=np.full(len(ag),BM+1,int); cap=BM
 for z,a in enumerate(ag):
  use=rid<a
  pa=np.arange(nf+2+BM); ln=nf; rn=nf+1
  s1=use[ei]&use[ej]
  for i,j in zip(ei[s1],ej[s1]): uni(pa,int(i),int(j))
  for i in np.flatnonzero(lf&use): uni(pa,int(i),ln)
  for i in np.flatnonzero(rt&use): uni(pa,int(i),rn)
  if fnd(pa,ln)==fnd(pa,rn): out[z]=0; cap=0; continue
  s2=use[a1]; c1=a1[s2]; c2=a2[s2]
  p1=0; p2=0; res=BM+1
  cq=min(cap,int((CX-a*ca)/cb)+1)             # 该A数量下再多B也贵过纯A,直接剪掉
  for j in range(max(cq,0)):
   nd=nf+2+j
   if bl[j]: uni(pa,nd,ln)
   if br[j]: uni(pa,nd,rn)
   while p1<len(bm) and bm[p1]==j:
    uni(pa,nf+2+int(b1[p1]),nf+2+int(b2[p1])); p1+=1
   while p2<len(c2) and c2[p2]==j:
    uni(pa,int(c1[p2]),nd); p2+=1
   if fnd(pa,ln)==fnd(pa,rn): res=j+1; break
  out[z]=res; cap=min(cap,res)
 return out

# 后置计算布尔并集有效占据体积,主循环不做
def ueff(job):
 a,b,sd=job
 g=np.random.default_rng(sd)
 cp=g.random((NA,3))*L
 zz=g.random(NA)*2-1; th=g.random(NA)*2*np.pi
 uu=np.c_[zz,np.sqrt(1-zz*zz)*np.cos(th),np.sqrt(1-zz*zz)*np.sin(th)]
 bc=g.random((BM,3))*L
 pt=np.random.default_rng(sd+7777).random((KP,3))*L
 tr=cKDTree(pt); oc=np.zeros(KP,bool)
 for k in range(a):
  a0=cp[k]-ha/2*uu[k]; b0=cp[k]+ha/2*uu[k]; vv=b0-a0
  for ss in sh:
   p=a0+ss*L; q=b0+ss*L
   x0=0.0; x1=1.0; ok=1
   for w in range(3):
    if abs(vv[w])<1e-12:
     if p[w]<0 or p[w]>L: ok=0; break
    else:
     xa=-p[w]/vv[w]; xb=(L-p[w])/vv[w]
     if xa>xb: xa,xb=xb,xa
     x0=max(x0,xa); x1=min(x1,xb)
     if x0>x1: ok=0; break
   if not ok or x1-x0<=1e-10: continue
   p0=p+x0*vv; q0=p+x1*vv; dv=q0-p0; ll=np.linalg.norm(dv)
   nn=max(1,int(np.ceil(ll/0.25)))
   e=np.linspace(0,1,nn+1); md=p0+((e[:-1]+e[1:])/2)[:,None]*dv
   qr=np.sqrt((ll/(2*nn))**2+ra*ra)+1e-9
   ix=[x for h in tr.query_ball_point(md,qr) for x in h]
   if not ix: continue
   ix=np.unique(np.array(ix,int)); ix=ix[~oc[ix]]
   if len(ix)==0: continue
   w=pt[ix]-p0; t=w@dv/(dv@dv); mk=(t>=0)&(t<=1)
   ix=ix[mk]; w=w[mk]-t[mk,None]*dv
   oc[ix[np.einsum('ij,ij->i',w,w)<=ra*ra]]=True
 if b>0:
  ix=[x for h in tr.query_ball_point(bc[:b],rb) for x in h]
  if ix: oc[np.unique(np.array(ix,int))]=True
 return oc.mean()

# 纯B基准单独跑,球数上界远高于混合方案
def sceneb(sd):
 g=np.random.default_rng(sd)
 bc=g.random((BB,3))*L
 tr,b1,b2=bpair(bc)
 od=np.argsort(np.maximum(b1,b2)); b1=b1[od]; b2=b2[od]; bm=np.maximum(b1,b2)
 bl=bc[:,0]<=rb+gap; br=bc[:,0]>=L-rb-gap
 pa=np.arange(BB+2); ln=BB; rn=BB+1; p1=0
 for j in range(BB):
  if bl[j]: uni(pa,j,ln)
  if br[j]: uni(pa,j,rn)
  while p1<len(bm) and bm[p1]==j:
   uni(pa,int(b1[p1]),int(b2[p1])); p1+=1
  if fnd(pa,ln)==fnd(pa,rn): return j+1
 return BB+1

def wlo(k,n):
 z=1.96; p=k/n; d=1+z*z/n
 return ((p+z*z/(2*n))/d)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d

def bnd(v,m):
 sv=np.sort(v[:m]); k=int(np.ceil(0.9*m)); b=int(sv[k-1])
 kr=k
 while kr<=m and wlo(kr,m)<0.90: kr+=1
 return b,int(sv[min(kr,m)-1]),sv

if __name__=='__main__':
 mp.freeze_support()
 nw=max(1,min(32,mp.cpu_count()-1)); t0=time.time()
 print('进程数',nw)
 print('A单体',round(va,6),'元/根',round(ca,6),' B单体',round(vb,6),'元/个',round(cb,6))
 print('成本按名义投入体积计,重合部分不扣除')
 pool=mp.Pool(nw)
 R=[]
 for x in pool.imap_unordered(scene,range(90001,90001+M),chunksize=1):
  R.append(x)
  if len(R)%50==0:
   print('场景',len(R),'/',M,'用时',round(time.time()-t0,1),'秒',flush=True)
 R=np.array(R)
 vb0=[]
 for x in pool.imap_unordered(sceneb,range(70001,70001+MB),chunksize=1):
  vb0.append(x)

 bp=np.zeros(len(ag),int); br=np.zeros(len(ag),int); pk=np.zeros(len(ag))
 for z in range(len(ag)):
  bp[z],br[z],sv=bnd(R[:,z],M)
  pk[z]=np.mean(R[:,z]<=bp[z])
 cp=ag*ca+bp*cb; cr=ag*ca+br*cb
 cp[bp>BM]=np.inf; cr[br>BM]=np.inf
 i1=int(np.argmin(cp)); i2=int(np.argmin(cr))
 ia=int(np.flatnonzero(bp==0)[0]); a0=int(ag[ia]); c0=a0*ca
 b0,b0r,_=bnd(np.array(vb0),MB); cb0=b0*cb

 print('纯A基准',a0,'根 成本',round(c0,4))
 print('纯B基准',b0,'个 成本',round(cb0,4))
 print('最优混合',int(ag[i1]),'根A',int(bp[i1]),'个B')
 print('导通概率',round(pk[i1],4),'Wilson下限',round(wlo(int(np.sum(R[:,i1]<=bp[i1])),M),4))
 print('A成本',round(ag[i1]*ca,4),'B成本',round(bp[i1]*cb,4),'总成本',round(cp[i1],4))
 print('体积分数 A',round(ag[i1]*va/10,4),'% B',round(bp[i1]*vb/10,4),'% 合计',round((ag[i1]*va+bp[i1]*vb)/10,4),'%')
 print('较纯A省',round((1-cp[i1]/c0)*100,2),'% 较纯B省',round((1-cp[i1]/cb0)*100,2),'%')
 print('稳健方案',int(ag[i2]),'根A',int(br[i2]),'个B 总成本',round(cr[i2],4))

 pl=[('纯A基准',a0,0),('最优混合',int(ag[i1]),int(bp[i1])),('稳健混合',int(ag[i2]),int(br[i2]))]
 uf={}
 for nm0,x,y in pl:
  z=list(pool.imap_unordered(ueff,[(x,y,80001+9*k) for k in range(MU)],chunksize=1))
  uf[nm0]=float(np.mean(z))
 pool.close(); pool.join()
 print('方案 名义体积分数% 有效占据% 重叠损失率%')
 for nm0,x,y in pl:
  fn=(x*va+y*vb)/10; fe=uf[nm0]*100
  print(nm0,round(fn,4),round(fe,4),round((1-fe/fn)*100,3))
 print('总耗时',round((time.time()-t0)/60,1),'分')

 with open('q4_boundary.csv','w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f)
  w.writerow(['nA','nB点估计','导通概率','nB稳健','A体积分数%','B体积分数%','A成本','B成本','总成本','稳健总成本'])
  for z in range(len(ag)):
   if bp[z]>BM: continue
   w.writerow([int(ag[z]),int(bp[z]),round(pk[z],4),int(br[z]),round(ag[z]*va/10,4),
               round(bp[z]*vb/10,4),round(ag[z]*ca,4),round(bp[z]*cb,4),
               round(cp[z],4),round(cr[z],4)])
 with open('q4_solution.csv','w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f)
  w.writerow(['方案','nA','nB','A体积分数%','B体积分数%','名义总体积分数%','有效占据%','总成本','导通概率'])
  w.writerow(['纯A基准',a0,0,round(a0*va/10,4),0,round(a0*va/10,4),round(uf['纯A基准']*100,4),round(c0,4),0.9])
  w.writerow(['纯B基准',0,b0,0,round(b0*vb/10,4),round(b0*vb/10,4),'',round(cb0,4),0.9])
  w.writerow(['最优混合',int(ag[i1]),int(bp[i1]),round(ag[i1]*va/10,4),round(bp[i1]*vb/10,4),
              round((ag[i1]*va+bp[i1]*vb)/10,4),round(uf['最优混合']*100,4),round(cp[i1],4),round(pk[i1],4)])
  w.writerow(['稳健混合',int(ag[i2]),int(br[i2]),round(ag[i2]*va/10,4),round(br[i2]*vb/10,4),
              round((ag[i2]*va+br[i2]*vb)/10,4),round(uf['稳健混合']*100,4),round(cr[i2],4),0.9])

 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans SC','Arial Unicode MS']
 plt.rcParams['axes.unicode_minus']=False

 blue='#3B5B92'; red='#C85A54'; green='#2A7F62'; gray='#536273'; pale='#DCE5EF'; sand='#E1A730'
 ok=bp<=BM
 x=ag[ok]*va/10; y=bp[ok]*vb/10

 fig,ax=plt.subplots(figsize=(7.4,5.0),dpi=160)
 ax.fill_between(x,y,y.max()*1.15+0.01,color=pale,alpha=0.75)
 ax.plot(x,y,color=blue,lw=2.2,label='90%导通可行边界')
 X,Y=np.meshgrid(np.linspace(max(0,x.min()-0.04),x.max()*1.01,160),np.linspace(0,y.max()*1.15+0.01,160))
 cs=ax.contour(X,Y,X*10/va*ca+Y*10/vb*cb,levels=8,colors=gray,linewidths=0.7,alpha=0.6)
 ax.clabel(cs,fontsize=7.5,fmt='%.1f')
 ax.scatter(ag[i1]*va/10,bp[i1]*vb/10,s=70,color=red,zorder=5,label='最低成本点')
 ax.scatter(ag[i2]*va/10,br[i2]*vb/10,s=62,marker='D',color=green,zorder=5,label='稳健方案')
 ax.annotate('可行域',xy=(0.86,0.55),xycoords='axes fraction',color=gray,fontsize=10)
 ax.set_xlabel('介质A名义体积分数（%）'); ax.set_ylabel('介质B名义体积分数（%）')
 ax.set_xlim(max(0,x.min()-0.04),x.max()*1.01); ax.set_ylim(0,y.max()*1.15+0.01)
 ax.grid(color=pale,lw=0.7); ax.spines[['top','right']].set_visible(False)
 ax.legend(loc='upper right',frameon=False,fontsize=9)
 fig.tight_layout(); fig.savefig('第四问图一_九成导通可行边界.png',format='png',bbox_inches='tight'); plt.close(fig)

 fig,ax=plt.subplots(figsize=(7.6,4.6),dpi=160)
 ax.plot(ag[ok],cp[ok],color=blue,lw=2.0,label='边界方案成本')
 ax.plot(ag[ok],cr[ok],color=green,lw=1.3,ls='--',alpha=0.85,label='稳健方案成本')
 ax.axhline(c0,color=gray,lw=1.1,ls=':',label='纯A基准 '+str(round(c0,3))+'元')
 ax.scatter([ag[i1]],[cp[i1]],s=70,color=red,zorder=5)
 ax.annotate(str(int(ag[i1]))+'根A + '+str(int(bp[i1]))+'个B\n'+str(round(cp[i1],3))+'元',
             xy=(ag[i1],cp[i1]),xytext=(0.34,0.72),textcoords='axes fraction',fontsize=9,color=red,
             arrowprops=dict(arrowstyle='->',color=red,lw=1.0))
 ax.set_xlabel('介质A根数'); ax.set_ylabel('总成本（元）')
 ax.set_ylim(cp[ok].min()-0.12,min(cp[ok].max(),c0+0.9))
 ax.grid(axis='y',color=pale,lw=0.8); ax.spines[['top','right']].set_visible(False)
 ax.legend(loc='upper left',frameon=False,fontsize=9)
 fig.tight_layout(); fig.savefig('第四问图二_边界方案总成本.png',format='png',bbox_inches='tight'); plt.close(fig)

 nm=['纯A基准','纯B基准','最优混合','稳健混合']
 av=np.array([a0,0,ag[i1],ag[i2]])*ca
 bv=np.array([0,b0,bp[i1],br[i2]])*cb
 fig,ax=plt.subplots(figsize=(7.0,4.5),dpi=160)
 xx=np.arange(4)
 ax.bar(xx,av,width=0.56,color=blue,label='介质A成本')
 ax.bar(xx,bv,width=0.56,bottom=av,color=sand,label='介质B成本')
 for i,v in enumerate(av+bv): ax.text(i,v+(av+bv).max()*0.02,round(v,3),ha='center',fontsize=9,color=gray)
 ax.set_xticks(xx); ax.set_xticklabels(nm); ax.set_ylabel('总成本（元）')
 ax.set_ylim(0,(av+bv).max()*1.22)
 ax.grid(False); ax.spines[['top','right']].set_visible(False)
 ax.legend(frameon=False,fontsize=9,loc='upper left')
 fig.tight_layout(); fig.savefig('第四问图三_各方案成本构成.png',format='png',bbox_inches='tight'); plt.close(fig)

 kk=np.arange(max(60,M//10),M+1,max(1,M//120)); ha_=[]; hb=[]
 for m in kk:
  q=np.array([bnd(R[:,z],m)[0] for z in range(len(ag))])
  c=ag*ca+q*cb; c[q>BM]=np.inf; j=int(np.argmin(c))
  ha_.append(c[j]); hb.append(ag[j])
 fig,ax=plt.subplots(figsize=(7.6,4.4),dpi=160)
 ax.plot(kk,ha_,color=blue,lw=1.8,label='当前最低成本')
 ax.axhline(cp[i1],color=red,lw=1.2,ls=':',label='收敛值 '+str(round(cp[i1],3))+'元')
 ax.set_xlabel('累计场景数'); ax.set_ylabel('最低总成本（元）')
 ax.grid(axis='y',color=pale,lw=0.8); ax.spines[['top','right']].set_visible(False)
 ax2=ax.twinx(); ax2.plot(kk,hb,color=green,lw=1.2,alpha=0.8,label='最优A根数')
 ax2.set_ylabel('最优介质A根数'); ax2.spines['top'].set_visible(False); ax2.tick_params(colors=gray)
 a_,b_=ax.get_legend_handles_labels(); c_,d_=ax2.get_legend_handles_labels()
 ax.legend(a_+c_,b_+d_,loc='lower right',frameon=False,fontsize=9)
 fig.tight_layout(); fig.savefig('第四问图四_蒙特卡洛收敛曲线.png',format='png',bbox_inches='tight'); plt.close(fig)
 print('已输出 2个csv 和 4张png')
