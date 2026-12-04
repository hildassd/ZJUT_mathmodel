import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'

import time
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool,cpu_count
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

L=10000.0
H=5000.0
r=30.0
hc=5000.0
gap=1.8
tol=1e-7
B=50
P=10
M0=1100
M1=8000
eps=0.01
v1=np.pi*r*r*hc
NV=L**3/v1
ph=np.arange(0.0080,0.0092+1e-12,0.0001)
nk=np.round(-np.log(1-ph)*NV).astype(int)   # 并集覆盖率反解根数,去掉打点估体积的噪声
nmx=int(nk[-1])
cut=2*r+gap+tol
sh=np.array([[i,j,k] for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)],float)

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
 con=({'type':'ineq','fun':lambda x:r*r-x[2]*x[2]-x[3]*x[3],'jac':j1},
      {'type':'ineq','fun':lambda x:r*r-x[4]*x[4]-x[5]*x[5],'jac':j2})
 bd=((0,1),(0,1),(-r,r),(-r,r),(-r,r),(-r,r))
 z=minimize(fun,[s0,t0,0,0,0,0],jac=jac,method='SLSQP',bounds=bd,
            constraints=con,options={'ftol':1e-10,'maxiter':80,'disp':False})
 return np.sqrt(max(z.fun,0.0))

def fnd(pa,x):
 while pa[x]!=x: pa[x]=pa[pa[x]]; x=pa[x]
 return x

def uni(pa,x,y):
 x=fnd(pa,x); y=fnd(pa,y)
 if x!=y: pa[y]=x

# 逐根加料+并查集,一次仿真直接给出临界根数
def one(a0):
 sd,rec=a0
 g=np.random.default_rng(sd)
 cap=4*nmx+8
 SP=np.empty((cap,3)); SQ=np.empty((cap,3)); pa=np.arange(cap+2)
 rid=np.zeros(cap,int); lf=np.zeros(cap,bool); rt=np.zeros(cap,bool)
 ed=[]; np0=0; ks=nmx+1
 for k in range(nmx):
  c=g.uniform(-H,H,3); z=g.uniform(-1,1); th=g.uniform(0,2*np.pi)
  u=np.array([z,np.sqrt(1-z*z)*np.cos(th),np.sqrt(1-z*z)*np.sin(th)])
  a=c-hc/2*u; b=c+hc/2*u; vv=b-a
  rx=r*np.sqrt(max(0.0,1-u[0]*u[0]))
  for ss in sh:
   p=a+ss*L; q=b+ss*L
   x0=0.0; x1=1.0; ok=1
   for w in range(3):                       # 板法切割,轴线落在盒内的部分
    if abs(vv[w])<1e-12:
     if p[w]<-H or p[w]>H: ok=0; break
    else:
     xa=(-H-p[w])/vv[w]; xb=(H-p[w])/vv[w]
     if xa>xb: xa,xb=xb,xa
     x0=max(x0,xa); x1=min(x1,xb)
     if x0>x1: ok=0; break
   if not ok or x1-x0<=1e-10: continue
   p0=p+x0*vv; q0=p+x1*vv
   i=np0; SP[i]=p0; SQ[i]=q0; rid[i]=k; np0+=1
   lf[i]=min(p0[0],q0[0])-rx+H<=gap+tol
   rt[i]=H-max(p0[0],q0[0])-rx<=gap+tol
   if lf[i]: uni(pa,i+2,0)
   if rt[i]: uni(pa,i+2,1)
   if i>0:
    dd,s,t=sgd(p0,q0,SP[:i],SQ[:i])
    ok1=dd<=gap+tol
    inr=(s>1e-9)&(s<1-1e-9)&(t>1e-9)&(t<1-1e-9)
    ok1=ok1|((dd<=cut)&inr)
    amb=(~ok1)&(dd<=cut)                    # 端部情形交给SLSQP精确复核
    for j in np.flatnonzero(ok1):
     uni(pa,i+2,j+2); ed.append((i,j))
    for j in np.flatnonzero(amb):
     if fnd(pa,i+2)==fnd(pa,j+2): continue
     if cyd(p0,q0,SP[j],SQ[j],s[j],t[j])<=gap+tol:
      uni(pa,i+2,j+2); ed.append((i,j))
  if fnd(pa,0)==fnd(pa,1): ks=k+1; break
 if rec: return ks,SP[:np0].copy(),SQ[:np0].copy(),rid[:np0].copy(),lf[:np0].copy(),rt[:np0].copy(),ed
 return ks

def pav(y,w):
 v=[]; ww=[]; st=[]; ed=[]
 for i in range(len(y)):
  v.append(y[i]); ww.append(w[i]); st.append(i); ed.append(i+1)
  while len(v)>1 and v[-2]>v[-1]:
   z=ww[-2]+ww[-1]
   v[-2]=(v[-2]*ww[-2]+v[-1]*ww[-1])/z
   ww[-2]=z; ed[-2]=ed[-1]
   v.pop(); ww.pop(); st.pop(); ed.pop()
 out=np.zeros(len(y))
 for a,b,z in zip(st,ed,v): out[a:b]=z
 return out

def calc(s,m):
 p=np.full(len(ph),np.nan); lo=p.copy(); up=p.copy(); hh=p.copy(); pi=p.copy()
 q=m>0; p[q]=s[q]/m[q]
 z=1.96; den=1+z*z/m[q]
 cen=(p[q]+z*z/(2*m[q]))/den
 hh[q]=z/den*np.sqrt(p[q]*(1-p[q])/m[q]+z*z/(4*m[q]*m[q]))
 lo[q]=np.maximum(0,cen-hh[q]); up[q]=np.minimum(1,cen+hh[q])
 pi[q]=pav(p[q],m[q])
 return p,pi,lo,up,hh

if __name__=='__main__':
 s=np.zeros(len(ph),int); m=np.zeros(len(ph),int); al=[]
 nw=max(1,min(cpu_count()-1,32)); seed=0; nt=0; t0=time.time()
 pool=Pool(nw)
 ids=np.arange(len(ph)); tag='初筛'; lim=M0
 while np.min(m[ids])<lim:
  nb=min(B,lim-int(np.min(m[ids]))); bt=time.time(); dn=0
  aa=[(2026+seed+i+1,0) for i in range(nb)]; seed+=nb
  for x in pool.imap_unordered(one,aa,chunksize=1):
   al.append(x); s+=(x<=nk); m+=1; nt+=1; dn+=1
   if dn%P==0 or dn==nb:
    p,pi,lo,up,hh=calc(s,m); q=np.flatnonzero((m>0)&(pi>=0.90))
    found=len(q)>0; j=q[0] if found else np.flatnonzero(m>0)[-1]; j0=max(0,j-1)
    hp=np.nanmax(hh[[j0,j]]); mg0=(0.90-up[j0])*100; mg1=(lo[j]-0.90)*100
    c1=j>0 and pi[j0]<0.90<=pi[j]; c2=hp<=eps
    c3=j>0 and up[j0]<0.90; c4=found and lo[j]>=0.90
    npg=min(100,np.min(m[ids])/lim*100); epg=min(100,(eps/max(hp,1e-12))**2*100)
    dpg=25*sum((c1,c2,c3,c4)); pg=(npg+epg+dpg)/3
    eta=max(0,lim-np.min(m[ids]))*(time.time()-bt)/dn/60
    print(tag,'任务',nt,'节点M',int(np.min(m[ids])),'总体',round(pg,1),'%',
          '样本',round(npg,1),'%','精度',round(epg,1),'%','条件',sum((c1,c2,c3,c4)),'/4',
          '候选',round(ph[j]*100,2),'状态','可行' if found else '待定',
          '前点上限余量',round(mg0,2),'候选下限余量',round(mg1,2),
          '最大半宽',round(hp*100,2),'预计剩余',round(eta,1),'分',flush=True)

 while True:
  p,pi,lo,up,hh=calc(s,m); q=np.flatnonzero((m>0)&(pi>=0.90))
  if len(q)==0:
   tag='扩展'; lim=M1
  else:
   j=q[0]; j0=max(0,j-1); tag='临界复核'; lim=M1
   hp=np.nanmax(hh[[j0,j]]); c1=j>0 and pi[j0]<0.90<=pi[j]
   c2=hp<=eps; c3=j>0 and up[j0]<0.90; c4=lo[j]>=0.90
   if c1 and c2 and c3 and c4: break
  if np.min(m[ids])>=lim: break

  nb=min(B,lim-int(np.min(m[ids]))); bt=time.time(); dn=0
  aa=[(2026+seed+i+1,0) for i in range(nb)]; seed+=nb
  for x in pool.imap_unordered(one,aa,chunksize=1):
   al.append(x); s+=(x<=nk); m+=1; nt+=1; dn+=1
   if dn%P==0 or dn==nb:
    p,pi,lo,up,hh=calc(s,m); q=np.flatnonzero((m>0)&(pi>=0.90))
    found=len(q)>0; j=q[0] if found else np.flatnonzero(m>0)[-1]; j0=max(0,j-1)
    hp=np.nanmax(hh[[j0,j]]); mg0=(0.90-up[j0])*100; mg1=(lo[j]-0.90)*100
    c1=j>0 and pi[j0]<0.90<=pi[j]; c2=hp<=eps
    c3=j>0 and up[j0]<0.90; c4=found and lo[j]>=0.90
    npg=min(100,np.min(m[ids])/lim*100); epg=min(100,(eps/max(hp,1e-12))**2*100)
    dpg=25*sum((c1,c2,c3,c4)); pg=(npg+epg+dpg)/3
    eta=max(0,lim-np.min(m[ids]))*(time.time()-bt)/dn/60
    print(tag,'任务',nt,'节点M',int(np.min(m[ids])),'总体',round(pg,1),'%',
          '样本',round(npg,1),'%','精度',round(epg,1),'%','条件',sum((c1,c2,c3,c4)),'/4',
          '候选',round(ph[j]*100,2),'状态','可行' if found else '待定',
          '前点上限余量',round(mg0,2),'候选下限余量',round(mg1,2),
          '最大半宽',round(hp*100,2),'预计剩余',round(eta,1),'分',flush=True)
 pool.close(); pool.join()

 p,pi,lo,up,hh=calc(s,m); nav=nk.astype(float)
 q=np.flatnonzero((m>0)&(pi>=0.90)); qr=np.flatnonzero((m>0)&(lo>=0.90))
 print('总耗时',round((time.time()-t0)/60,1),'分')
 print('体积分数  原始概率  保序概率  Wilson区间  M  平均根数')
 for i in np.flatnonzero(m>0):
  print(round(ph[i]*100,2),round(p[i]*100,2),round(pi[i]*100,2),
        [round(float(lo[i]*100),2),round(float(up[i]*100),2)],m[i],round(nav[i],1))
 if len(q): print('最低填充量',round(ph[q[0]]*100,2),'%')
 else: print('最低填充量','区间内未找到')
 if len(qr): print('稳健填充量',round(ph[qr[0]]*100,2),'%')
 else: print('稳健填充量','区间内未确认')

 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans SC','Arial Unicode MS']
 plt.rcParams['axes.unicode_minus']=False
 plt.rcParams['svg.fonttype']='none'
 blue='#3B5B92'; red='#C85A54'; green='#2A7F62'; gray='#536273'; pale='#DCE5EF'; sand='#E1A730'
 ix=np.flatnonzero(m>0); x=ph[ix]*100
 av=np.array(al,float); fv=(1-np.exp(av*np.log(1-1/NV)))*100   # 临界根数换算体积分数
 nq=np.quantile(av,0.90); fq=np.quantile(fv,0.90)

 fig,ax=plt.subplots(figsize=(7.6,4.9),dpi=160)
 ax.errorbar(x,p[ix]*100,yerr=[(p[ix]-lo[ix])*100,(up[ix]-p[ix])*100],fmt='o',
             color=gray,ecolor='#AEBAC7',elinewidth=1.1,capsize=3,ms=4.5,label='原始估计与95%区间')
 ax.plot(x,pi[ix]*100,'o-',color=blue,lw=2.2,ms=4.5,label='保序导通概率')
 ax.axhline(90,color=red,lw=1.3,ls='--',label='90%约束')
 if len(q):
  j=q[0]; ax.axvspan(ph[j]*100-0.0045,ph[j]*100+0.0045,color=green,alpha=0.13)
  ax.axvline(ph[j]*100,color=green,lw=1.4,ls=':',label='最低填充量')
 ax.set_xlabel('介质A体积分数（%）'); ax.set_ylabel('导通概率（%）')
 ax.set_ylim(max(70,np.nanmin(lo[ix])*100-3),100.6)
 ax.grid(axis='y',color=pale,lw=0.8); ax.spines[['top','right']].set_visible(False)
 ax2=ax.twinx(); ax2.bar(x,m[ix],width=0.0045,color=blue,alpha=0.10,label='各节点模拟次数')
 ax2.set_ylabel('模拟次数'); ax2.spines['top'].set_visible(False); ax2.tick_params(colors=gray)
 a,b=ax.get_legend_handles_labels(); c,d=ax2.get_legend_handles_labels()
 ax.legend(a+c,b+d,loc='lower right',frameon=False,fontsize=9)
 fig.tight_layout()
 fig.savefig('q3_fig1_threshold.svg',format='svg',bbox_inches='tight')
 plt.close(fig)

 # 临界根数分布与经验分位
 fig,ax=plt.subplots(figsize=(7.6,4.6),dpi=160)
 ax.hist(av,bins=40,color=blue,alpha=0.35,edgecolor='white',lw=0.6,label='临界根数分布')
 ax.axvline(nq,color=green,lw=1.5,ls=':',label='90%分位 '+str(int(np.ceil(nq)))+' 根')
 ax.set_xlabel('临界根数 N*'); ax.set_ylabel('频数')
 ax.grid(axis='y',color=pale,lw=0.8); ax.spines[['top','right']].set_visible(False)
 ax3=ax.twinx()
 sv=np.sort(av); cd=np.arange(1,len(sv)+1)/len(sv)*100
 ax3.plot(sv,cd,color=red,lw=1.8,label='经验分布函数')
 ax3.axhline(90,color=gray,lw=1.0,ls='--')
 ax3.set_ylabel('累积导通概率（%）'); ax3.set_ylim(0,102)
 ax3.spines['top'].set_visible(False)
 a,b=ax.get_legend_handles_labels(); c,d=ax3.get_legend_handles_labels()
 ax.legend(a+c,b+d,loc='upper left',frameon=False,fontsize=9)
 fig.tight_layout()
 fig.savefig('q3_fig2_ncrit.svg',format='svg',bbox_inches='tight')
 plt.close(fig)

 # 分位数收敛
 fig,ax=plt.subplots(figsize=(7.6,4.2),dpi=160)
 kk=np.arange(50,len(fv)+1,max(1,len(fv)//150))
 rq=[np.quantile(fv[:i],0.90) for i in kk]
 dq=max(np.quantile(fv,0.91)-np.quantile(fv,0.89),1e-9)
 se=np.sqrt(0.9*0.1/kk)*dq/0.02          # 分位数渐近标准误
 ax.fill_between(kk,fq-1.96*se,fq+1.96*se,color=blue,alpha=0.12,label='95%渐近误差带')
 ax.plot(kk,rq,color=blue,lw=1.8,label='累计90%分位')
 ax.axhline(fq,color=green,lw=1.2,ls=':',label='收敛值 '+str(round(fq,3))+'%')
 ax.set_xlabel('累计仿真次数'); ax.set_ylabel('90%分位体积分数（%）')
 ax.grid(axis='y',color=pale,lw=0.8); ax.spines[['top','right']].set_visible(False)
 ax.legend(loc='upper right',frameon=False,fontsize=9)
 fig.tight_layout()
 fig.savefig('q3_fig3_convergence.svg',format='svg',bbox_inches='tight')
 plt.close(fig)

 # 单次构型的导通通路
 ks,SP,SQ,rid,lf,rt,ed=one((20260001,1))
 nn=len(SP); ad=[[] for _ in range(nn)]
 for i,j in ed: ad[i].append(j); ad[j].append(i)
 pr=-np.ones(nn,int); st=[i for i in range(nn) if lf[i]]; vs=np.zeros(nn,bool)
 for i in st: vs[i]=1
 tgt=-1
 while st:
  xx=st.pop(0)
  if rt[xx]: tgt=xx; break
  for j in ad[xx]:
   if not vs[j]: vs[j]=1; pr[j]=xx; st.append(j)
 pt=[]
 while tgt>=0: pt.append(tgt); tgt=pr[tgt]
 pt=set(pt)
 fig=plt.figure(figsize=(7.4,6.2),dpi=160); ax=fig.add_subplot(111,projection='3d')
 sg=[[tuple(SP[i]),tuple(SQ[i])] for i in range(nn) if i not in pt]
 ax.add_collection3d(Line3DCollection(sg,colors='#AFB8C4',lw=0.5,alpha=0.5))
 sg=[[tuple(SP[i]),tuple(SQ[i])] for i in sorted(pt)]
 ax.add_collection3d(Line3DCollection(sg,colors=sand,lw=2.6))
 for xf in (-H,H):
  yy,zz=np.meshgrid([-H,H],[-H,H])
  ax.plot_surface(np.full_like(yy,xf,dtype=float),yy,zz,color=sand,alpha=0.16,shade=False)
 ax.set_xlim(-H,H); ax.set_ylim(-H,H); ax.set_zlim(-H,H)
 ax.set_xlabel('X / nm'); ax.set_ylabel('Y / nm'); ax.set_zlabel('Z / nm')
 ax.set_box_aspect((1,1,1)); ax.view_init(18,-58)
 ax.set_title('临界构型导通通路（N*='+str(ks)+'）',pad=6)
 hd=[Line2D([0],[0],color=sand,lw=2.6),Line2D([0],[0],color='#B7BFC9',lw=1.2)]
 ax.legend(hd,['构成通路的介质A','未构成通路的介质A'],loc='upper left',frameon=False,fontsize=9)
 fig.tight_layout()
 fig.savefig('q3_fig4_network.svg',format='svg',bbox_inches='tight')
 plt.close(fig)
