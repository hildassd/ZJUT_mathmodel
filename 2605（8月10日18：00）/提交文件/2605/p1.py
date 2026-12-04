from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize

# 两条有限轴线段的最短距离（返回距离及对应参数）
def seg(a, b, c, d):
    p, q, w = b - a, d - c, a - c
    A, B, C = p @ p, p @ q, q @ q
    D, E = p @ w, q @ w
    st = [(0, np.clip(E / C, 0, 1)),
          (1, np.clip((B + E) / C, 0, 1)),
          (np.clip(-D / A, 0, 1), 0),
          (np.clip((B - D) / A, 0, 1), 1)]
    h = A * C - B * B
    if h > 1e-10:
        s, t = (B * E - C * D) / h, (A * E - B * D) / h
        if 0 <= s <= 1 and 0 <= t <= 1:
            st.append((s, t))
    return min((np.linalg.norm(w + s * p - t * q), s, t) for s, t in st)

# 两个有限平底圆柱的精确距离（通过数值优化求解）
def cdis(a, b, c, d, e1, e2, f1, f2, s, t):
    p, q, w = b - a, d - c, a - c
    M = np.column_stack((p, -q, 30 * e1, 30 * e2, -30 * f1, -30 * f2))
    x = np.array([s, t, 0., 0., 0., 0.])
    v = c + t * q - a - s * p
    x[2:4] = [v @ e1 / 30, v @ e2 / 30]
    x[4:6] = [-v @ f1 / 30, -v @ f2 / 30]
    for z in (x[2:4], x[4:6]):
        if z @ z > 1:
            z /= np.linalg.norm(z)

    def fun(x):
        z = w + M @ x
        return z @ z

    def jac(x):
        return 2 * M.T @ (w + M @ x)

    con = [{'type': 'ineq', 'fun': lambda x: 1 - x[2]**2 - x[3]**2},
           {'type': 'ineq', 'fun': lambda x: 1 - x[4]**2 - x[5]**2}]
    bd = [(0, 1), (0, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1)]
    ans = minimize(fun, x, jac=jac, bounds=bd, constraints=con,
                   method='SLSQP', options={'ftol': 1e-12, 'maxiter': 100})
    return np.sqrt(max(ans.fun, 0))

# 主计算流程
if __name__ == "__main__":
    f = Path(__file__).resolve().parent / '处理后坐标.xlsx'
    wb = load_workbook(f, data_only=True)

    for sn in wb.sheetnames:
        ws = wb[sn]
        a = np.array([[ws.cell(i, j).value for j in range(1, 7)]
                      for i in range(2, ws.max_row + 1)], dtype=float)
        p, q = a[:, :3], a[:, 3:]
        n = len(a)
        g = [[] for _ in range(n)]

        # 计算每个圆柱的轴线单位方向向量
        u = q - p
        u = u / np.linalg.norm(u, axis=1)[:, None]

        # 构造每个圆柱轴线方向的局部正交基（用于参数化底面圆周）
        e1 = np.zeros_like(u)
        for i in range(n):
            z = np.array([1., 0., 0.]) if abs(u[i, 0]) < .9 else np.array([0., 1., 0.])
            e1[i] = np.cross(u[i], z)
            e1[i] /= np.linalg.norm(e1[i])
        e2 = np.cross(u, e1)

        # 建立导通图
        for i in range(n):
            for j in range(i + 1, n):
                ds, s, t = seg(p[i], q[i], p[j], q[j])
                # 粗略筛选（轴线距离 > 61.8 则表面距离必大于 1.8）
                if ds <= 61.8:
                    d0 = cdis(p[i], q[i], p[j], q[j],
                              e1[i], e2[i], e1[j], e2[j], s, t)
                    if d0 <= 1.8 + 1e-7:
                        g[i].append(j)
                        g[j].append(i)

        # 识别与左带电面（X = -5000）导通的圆柱
        rx = 30 * np.sqrt(1 - u[:, 0]**2)  # 圆柱在X轴方向上的半径投影
        L = np.where(np.minimum(p[:, 0], q[:, 0]) - rx + 5000 <= 1.8)[0]

        # 识别与右带电面（X = 5000）导通的圆柱
        R = set(np.where(5000 - np.maximum(p[:, 0], q[:, 0]) - rx <= 1.8)[0])

        # 从左带电面开始 BFS/DFS 搜索
        vis = set(L.tolist())
        que = L.tolist()
        pre = {i: -1 for i in L}
        for x in que:
            for y in g[x]:
                if y not in vis:
                    vis.add(y)
                    pre[y] = x
                    que.append(y)

        ok = len(vis & R) > 0
        print(sn, '导通' if ok else '不导通')
        if ok:
            x = next(iter(vis & R))
            road = []
            while x != -1:
                road.append(x)
                x = pre[x]
            road.reverse()
            s0 = '左带电面 -> ' + ' -> '.join('导体' + str(x + 1) for x in road)
            print('代表性通路：', s0 + ' -> 右带电面')
        else:
            # 未导通时，仅输出一条最远可达路径（不输出距离）
            x = max(vis, key=lambda i: max(p[i, 0], q[i, 0]) + rx[i])
            road = []
            while x != -1:
                road.append(x)
                x = pre[x]
            road.reverse()
            s0 = '左带电面 -> ' + ' -> '.join('导体' + str(x + 1) for x in road)
            print('代表性未贯通路线：', s0 + ' -> 未到达右带电面')