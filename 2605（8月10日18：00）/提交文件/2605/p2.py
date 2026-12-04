import sys
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool, cpu_count, freeze_support

def seg(a, b, c, d):
    p, q, w = b-a, d-c, a-c
    A, B, C = p@p, p@q, q@q
    D, E = p@w, q@w
    st = [(0, np.clip(E/C, 0, 1)),
          (1, np.clip((B+E)/C, 0, 1)),
          (np.clip(-D/A, 0, 1), 0),
          (np.clip((B-D)/A, 0, 1), 1)]
    h = A*C-B*B
    if h > 1e-10:
        s, t = (B*E-C*D)/h, (A*E-B*D)/h
        if 0 <= s <= 1 and 0 <= t <= 1:
            st.append((s, t))
    return min((np.linalg.norm(w+s*p-t*q), s, t) for s, t in st)

def cdis(a, b, c, d, e1, e2, f1, f2, s, t):
    p, q, w = b-a, d-c, a-c
    M = np.column_stack((p, -q, 30*e1, 30*e2, -30*f1, -30*f2))
    x = np.array([s, t, 0., 0., 0., 0.])
    v = c+t*q-a-s*p
    x[2:4] = [v@e1/30, v@e2/30]
    x[4:6] = [-v@f1/30, -v@f2/30]
    for z in (x[2:4], x[4:6]):
        if z@z > 1:
            z /= np.linalg.norm(z)
    def fun(x):
        z = w+M@x
        return z@z
    def jac(x):
        return 2*M.T@(w+M@x)
    con = [{'type':'ineq', 'fun':lambda x:1-x[2]**2-x[3]**2},
           {'type':'ineq', 'fun':lambda x:1-x[4]**2-x[5]**2}]
    bd = [(0,1),(0,1),(-1,1),(-1,1),(-1,1),(-1,1)]
    ans = minimize(fun, x, jac=jac, bounds=bd, constraints=con,
                   method='SLSQP', options={'ftol':1e-12, 'maxiter':100})
    return np.sqrt(max(ans.fun, 0))

# 按第一问规则把越界轴线截断并平移到对侧
def cut(a, b):
    v = b-a
    tt = [0., 1.]
    for j in range(3):
        if abs(v[j]) > 1e-12:
            for z in (-5000., 5000.):
                t = (z-a[j])/v[j]
                if 1e-10 < t < 1-1e-10:
                    tt.append(t)
    tt = sorted(set(np.round(tt, 12)))
    ss = []
    for i in range(len(tt)-1):
        t1, t2 = tt[i], tt[i+1]
        mid = a+(t1+t2)/2*v
        sh = -np.floor((mid+5000)/10000)*10000
        x = np.clip(a+t1*v+sh, -5000, 5000)
        y = np.clip(a+t2*v+sh, -5000, 5000)
        ss.append((x, y))
    return ss

fs = np.arange(.005, .0101, .001)

# 一次嵌套Monte Carlo试验
def one(z0):
    sd, kn = z0
    np.random.seed(sd)
    pt = np.random.uniform(-5000, 5000, (kn, 3))
    oc = np.zeros(kn, dtype=bool)
    ps, qs, rid, ns = [], [], [], np.zeros(len(fs), dtype=int)
    k, n = 0, 0

    # 逐根加入介质，空间点只记是否至少落入一根圆柱
    while k < len(fs):
        n += 1
        c = np.random.uniform(-5000, 5000, 3)
        z = 2*np.random.rand()-1
        th = 2*np.pi*np.random.rand()
        u = np.array([z, np.sqrt(1-z*z)*np.cos(th),
                      np.sqrt(1-z*z)*np.sin(th)])
        ss = cut(c-2500*u, c+2500*u)
        for a, b in ss:
            ps.append(a); qs.append(b); rid.append(n)
            ii = np.where(~oc)[0]
            lo, hi = np.minimum(a,b)-30, np.maximum(a,b)+30
            x = pt[ii]
            bb = np.all((x >= lo) & (x <= hi), axis=1)
            jj = ii[bb]
            if len(jj):
                v = b-a
                h = np.linalg.norm(v)
                w = pt[jj]-a
                zz = w@(v/h)
                rr = np.einsum('ij,ij->i', w, w)-zz*zz
                inn = (zz >= -1e-7) & (zz <= h+1e-7) & (rr <= (30+1e-7)**2)
                oc[jj[inn]] = True
        f = oc.mean()
        while k < len(fs) and f >= fs[k]:
            ns[k] = n
            k += 1

    p, q = np.array(ps), np.array(qs)
    rid = np.array(rid)
    N = len(p)
    g = [[] for _ in range(N)]
    u = q-p
    u = u/np.linalg.norm(u, axis=1)[:,None]
    e1 = np.zeros_like(u)
    for i in range(N):
        z = np.array([1.,0.,0.]) if abs(u[i,0]) < .9 else np.array([0.,1.,0.])
        e1[i] = np.cross(u[i], z)
        e1[i] /= np.linalg.norm(e1[i])
    e2 = np.cross(u, e1)

    # 包围盒安全初筛后，沿用第一问的精确距离和建图方法
    lo, hi = np.minimum(p,q), np.maximum(p,q)
    for i in range(N):
        gp = np.maximum(0, np.maximum(lo[i],lo[i+1:])-np.minimum(hi[i],hi[i+1:]))
        jj = np.where(np.einsum('ij,ij->i', gp, gp) <= 61.8**2)[0]+i+1
        for j in jj:
            ds, s, t = seg(p[i],q[i],p[j],q[j])
            if ds <= 61.8:
                d0 = cdis(p[i],q[i],p[j],q[j],e1[i],e2[i],e1[j],e2[j],s,t)
                if d0 <= 1.8+1e-7:
                    g[i].append(j); g[j].append(i)

    rx = 30*np.sqrt(1-u[:,0]**2)
    L = np.where(np.minimum(p[:,0],q[:,0])-rx+5000 <= 1.8)[0]
    R = set(np.where(5000-np.maximum(p[:,0],q[:,0])-rx <= 1.8)[0])
    ans = np.zeros(len(fs))
    for k in range(len(fs)):
        nk = ns[k]
        vis = set(i for i in L if rid[i] <= nk)
        que = list(vis)
        for x in que:
            for y in g[x]:
                if rid[y] <= nk and y not in vis:
                    vis.add(y); que.append(y)
        ans[k] = any(rid[x] <= nk for x in vis & R)
    vio = int(np.any(np.diff(ans) < 0))
    return ans, ns, vio

if __name__ == '__main__':
    freeze_support()
    mx, kn = 5000, 200000
    bs, ep = 100, .03
    if len(sys.argv) > 1: mx = int(sys.argv[1])
    if len(sys.argv) > 2: kn = int(sys.argv[2])
    nw = max(1, cpu_count()-1)
    if len(sys.argv) > 3: nw = int(sys.argv[3])
    if len(sys.argv) > 4: ep = float(sys.argv[4])
    if len(sys.argv) > 5: bs = int(sys.argv[5])
    nw = min(nw, bs)

    cnt = np.zeros(len(fs))
    num = np.zeros(len(fs))
    m, nv = 0, 0
    z = 1.96
    with Pool(nw) as pool:
        while m < mx:
            nb = min(bs, mx-m)
            z0 = ((2026+m+i, kn) for i in range(nb))
            for a, b, v in pool.imap_unordered(one, z0, chunksize=1):
                cnt += a
                num += b
                nv += v
            m += nb
            pr = cnt/m
            h = z/(1+z*z/m)*np.sqrt(pr*(1-pr)/m+z*z/(4*m*m))
            print(m, round(h.max(),4))
            if h.max() <= ep:
                break

    pr = cnt/m
    nn = num/m
    cc = (pr+z*z/(2*m))/(1+z*z/m)
    h = z/(1+z*z/m)*np.sqrt(pr*(1-pr)/m+z*z/(4*m*m))
    ll, uu = np.maximum(0,cc-h), np.minimum(1,cc+h)
    print('体积分数  平均导体数  模拟次数  导通次数  导通概率  区间下限  区间上限')
    for i in range(len(fs)):
        print(round(fs[i]*100,2), round(nn[i],1), m, int(cnt[i]),
              round(pr[i],4), round(ll[i],4), round(uu[i],4))
    print('单调性违反次数', nv)

    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei','Noto Sans CJK SC']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['svg.fonttype'] = 'none'
    x = fs*100
    fig, ax1 = plt.subplots(figsize=(8.4,5.2))
    ax1.fill_between(x, ll*100, uu*100, color='#3C5488', alpha=.16,
                     label='Wilson 95%置信区间')
    ax1.plot(x, pr*100, 'o-', color='#3C5488', lw=2.2, ms=6,
             label='导通概率')
    ax1.set_xlabel('体积分数（%）')
    ax1.set_ylabel('导通概率（%）', color='#3C5488')
    ax1.tick_params(axis='y', labelcolor='#3C5488')
    ax1.set_xlim(.5,1.0); ax1.set_ylim(0,100)
    ax1.set_xticks(x)
    ax1.grid(axis='y', color='#D9D9D9', lw=.8, alpha=.65)
    ax2 = ax1.twinx()
    ax2.plot(x, nn, 's--', color='#E64B35', lw=2, ms=5.5,
             label='平均导体数量')
    ax2.set_ylabel('平均导体数量（根）', color='#E64B35')
    ax2.tick_params(axis='y', labelcolor='#E64B35')
    for ax in (ax1,ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_color('#666666')
    a1, b1 = ax1.get_legend_handles_labels()
    a2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(a1+a2, b1+b2, frameon=False, loc='upper left')
    plt.tight_layout()
    plt.savefig('问题二_导通概率与置信区间.svg', format='svg', bbox_inches='tight')
    plt.show()

