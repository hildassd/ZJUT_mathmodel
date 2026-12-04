"""
演示：用 scipy.optimize.milp 做 Q4 真正的0-1整数规划精确求解
对比：当前代码的"拍照枚举+射击贪心"混合启发式
"""
import numpy as np
import pandas as pd
import time, os, sys
sys.stdout.reconfigure(encoding='utf-8')
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import milp, LinearConstraint, Bounds

# ═══════════════════════════════════════════════
# 工具说明
# ═══════════════════════════════════════════════
print('='*70)
print('工具说明')
print('='*70)
print('''
scipy.optimize.milp (scipy >= 1.9.0, 内置, 无需额外安装):
  - 封装了 HiGHS 开源求解器 (https://highs.dev)
  - 求解 混合整数线性规划 (Mixed-Integer Linear Programming)
  - API: milp(c, constraints, bounds, integrality)
  - 对0-1变量设置: integrality=1, bounds=(0,1)
  - 返回全局精确最优解 (不是启发式)

pulp (需要 pip install pulp):
  - Python 建模库, 提供高层API定义变量/约束/目标
  - 默认捆绑 CBC 求解器 (COIN-OR Branch & Cut)
  - 完整的分支定界/割平面实现
  - 更适合教学和复杂模型

本文选用 scipy.optimize.milp (无需额外安装, HiGHS 性能足够)
''')

# ═══════════════════════════════════════════════
# 准备数据 (复用 Q4 代码的轨迹生成和约束扫描)
# ═══════════════════════════════════════════════
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '..', '..', '..')

SHOOT_D_MIN, SHOOT_D_MAX = 5.0, 30.0
SHOOT_V_MAX, SHOOT_A_MAX = 2.0, 1.5
SHOOT_PREP_TIME = 1.5
PHOTO_D_MIN, PHOTO_D_MAX = 10.0, 40.0
PHOTO_V_MAX, PHOTO_A_MAX = 1.5, 1.5
PHOTO_PREP_TIME = 0.5
PHOTO_ANGLE_MIN = 60.0
HIT_RATE = 0.85
TASK_MIN_SEP = 1.5
STEP = 3; DTE = STEP * 0.1

df31 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式1(4Hz)')
df32 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式2(5Hz)')
t31 = df31['时间(s)'].values;  x31 = df31['X坐标(m)'].values;  y31 = df31['Y坐标(m)'].values
t32 = df32['时间(s)'].values;  x32 = df32['X坐标(m)'].values;  y32 = df32['Y坐标(m)'].values

tree = cKDTree(np.column_stack([x31, y31]))
_, idxs = tree.query(np.column_stack([x32, y32]))
dt_sp = np.median(t31[idxs] - t32); t32a = t32 + dt_sp
t_all = np.concatenate([t31, t32a]); order = np.argsort(t_all); t_all = t_all[order]
x_all = np.concatenate([x31, x32])[order]; y_all = np.concatenate([y31, y32])[order]
_, ui = np.unique(t_all.round(decimals=4), return_index=True)
t_all, x_all, y_all = t_all[ui], x_all[ui], y_all[ui]
xs = gaussian_filter1d(x_all, sigma=4); ys = gaussian_filter1d(y_all, sigma=4)
ts = max(t31.min(), t32a.min()); te = min(t31.max(), t32a.max())
t_10hz = np.arange(ts, te, 0.1)
tx = np.interp(t_10hz, t_all, xs); ty = np.interp(t_10hz, t_all, ys)

# 运动学
vx = (tx[STEP:] - tx[:-STEP]) / DTE; vy = (ty[STEP:] - ty[:-STEP]) / DTE
v = np.sqrt(vx**2 + vy**2); a_raw = np.abs(np.diff(v) / DTE)
eff_len = len(a_raw)
v_eff, a_eff = v[:eff_len], a_raw
x_eff, y_eff, t_eff = tx[:eff_len], ty[:eff_len], t_10hz[:eff_len]

# 加载目标
shoot_df = pd.read_excel(os.path.join(DATA, '附件4.xlsx'), sheet_name='射击目标')
photo_df = pd.read_excel(os.path.join(DATA, '附件4.xlsx'), sheet_name='拍照目标')
s_tgts = shoot_df[['X坐标(m)', 'Y坐标(m)']].values; s_ids = shoot_df['编号'].values
p_tgts = photo_df[['X坐标(m)', 'Y坐标(m)']].values; p_ids = photo_df['编号'].values

# 全量约束扫描
SP = int(np.ceil(SHOOT_PREP_TIME / DTE))
PP = int(np.ceil(PHOTO_PREP_TIME / DTE))
sf, pf = [], []
for i in range(SP, len(v_eff)):
    for j, (tx_t, ty_t) in enumerate(s_tgts):
        ok = True
        for off in range(-SP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx_t)**2 + (y_eff[idx]-ty_t)**2)
            if not (SHOOT_D_MIN <= d <= SHOOT_D_MAX and v_eff[idx] <= SHOOT_V_MAX and a_eff[idx] <= SHOOT_A_MAX):
                ok = False; break
        if ok: sf.append((i, j, np.sqrt((x_eff[i]-tx_t)**2+(y_eff[i]-ty_t)**2), t_eff[i]))
    for j, (tx_t, ty_t) in enumerate(p_tgts):
        ok = True
        for off in range(-PP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx_t)**2 + (y_eff[idx]-ty_t)**2)
            if not (PHOTO_D_MIN <= d <= PHOTO_D_MAX and v_eff[idx] <= PHOTO_V_MAX and a_eff[idx] <= PHOTO_A_MAX):
                ok = False; break
        if ok: pf.append((i, j, np.sqrt((x_eff[i]-tx_t)**2+(y_eff[i]-ty_t)**2), t_eff[i]))

print(f'\n扫描结果: 射击候选{len(sf)}个, 拍照候选{len(pf)}个')

# ═══════════════════════════════════════════════
# 候选窗口压缩 (每个时刻-目标对 → 候选任务)
# ═══════════════════════════════════════════════
# 对每个射击/拍照候选, 只保留最早、距离最优、末尾的代表性时刻
def compress(candidates, task_type):
    groups = {}
    for c in candidates:
        i, j, d, ti = c
        groups.setdefault(j, []).append((i, d, ti))
    windows = []
    for j, cands in groups.items():
        cands.sort(key=lambda x: x[0])
        runs = []; run_start = cands[0]; prev_i = cands[0][0]
        for c in cands[1:]:
            if c[0] - prev_i > 2: runs.append((run_start[0], prev_i, j)); run_start = c
            prev_i = c[0]
        runs.append((run_start[0], prev_i, j))
        for i_start, i_end, jj in runs:
            wc = [c for c in cands if i_start <= c[0] <= i_end]
            best = min(wc, key=lambda x: x[1])
            windows.append({'idx': best[0], 'target': jj, 'dist': best[1],
                           'time': best[2]})
    return windows

w_photo = compress(pf, 'photo'); w_shoot = compress(sf, 'shoot')
print(f'压缩后: 拍照候选{len(w_photo)}个, 射击候选{len(w_shoot)}个')

# 为拍照候选计算角度
for w in w_photo:
    tx_t, ty_t = p_tgts[w['target']]
    w['angle'] = np.degrees(np.arctan2(ty_t - y_eff[w['idx']], tx_t - x_eff[w['idx']]))

# ═══════════════════════════════════════════════
# 方法1: scipy.optimize.milp 真正的0-1整数规划
# ═══════════════════════════════════════════════
print('\n' + '='*70)
print('方法1: scipy.optimize.milp (HiGHS求解器, 全局精确最优)')
print('='*70)

t0 = time.time()

n_p = len(w_photo); n_s = len(w_shoot)
n_vars = n_p + n_s  # 决策变量: [x_photo_0...x_photo_np-1, x_shoot_0...x_shoot_ns-1]

# 目标函数系数 (最大化拍照数+0.85*射击数 → 最小化负数)
c = np.zeros(n_vars)
c[:n_p] = -1.0        # 拍照价值=1
c[n_p:] = -HIT_RATE    # 射击价值=0.85

# 整数约束: 所有变量都是0-1
integrality = np.ones(n_vars, dtype=int)
bounds = Bounds(0, 1)

# 构建约束矩阵 A_ub @ x <= b_ub
A_rows = []; b_ub = []

# 约束1: 每个拍照目标至多1次
for j in range(18):
    row = np.zeros(n_vars)
    for pi, w in enumerate(w_photo):
        if w['target'] == j: row[pi] = 1
    if row.sum() > 0: A_rows.append(row); b_ub.append(1)

# 约束2: 每个射击目标至多1次
for j in range(18):
    row = np.zeros(n_vars)
    for si, w in enumerate(w_shoot):
        if w['target'] == j: row[si + n_p] = 1
    if row.sum() > 0: A_rows.append(row); b_ub.append(1)

# 约束3: 时间冲突 (任何两个任务间隔<1.5s不能同时选)
# 拍照 vs 拍照
for pi in range(n_p):
    for pj in range(pi+1, n_p):
        if abs(w_photo[pi]['time'] - w_photo[pj]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[pi] = 1; row[pj] = 1
            A_rows.append(row); b_ub.append(1)
# 射击 vs 射击
for si in range(n_s):
    for sj in range(si+1, n_s):
        if abs(w_shoot[si]['time'] - w_shoot[sj]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[n_p+si] = 1; row[n_p+sj] = 1
            A_rows.append(row); b_ub.append(1)
# 拍照 vs 射击
for pi in range(n_p):
    for si in range(n_s):
        if abs(w_photo[pi]['time'] - w_shoot[si]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[pi] = 1; row[n_p+si] = 1
            A_rows.append(row); b_ub.append(1)

# 约束4: 同目标拍照角度差 >= 60°
for j in range(18):
    same_target = [(pi, w) for pi, w in enumerate(w_photo) if w['target'] == j]
    for ai in range(len(same_target)):
        for aj in range(ai+1, len(same_target)):
            diff = abs(same_target[ai][1]['angle'] - same_target[aj][1]['angle'])
            if diff > 180: diff = 360 - diff
            if diff < PHOTO_ANGLE_MIN:
                row = np.zeros(n_vars)
                row[same_target[ai][0]] = 1; row[same_target[aj][0]] = 1
                A_rows.append(row); b_ub.append(1)

print(f'  决策变量: {n_vars}个 (拍照{n_p}+射击{n_s})')
print(f'  约束条件: {len(A_rows)}个')
print(f'  0-1变量: 全部 ({n_vars}个)')

A_ub = np.array(A_rows) if A_rows else np.empty((0, n_vars))
b_ub = np.array(b_ub) if b_ub else np.empty(0)
constraints = LinearConstraint(A_ub, -np.inf, b_ub)

# 求解
result = milp(c, constraints=constraints, bounds=bounds,
              integrality=integrality,
              options={'disp': False, 'time_limit': 30})

t_milp = time.time() - t0

if result.success:
    x_opt = result.x
    photo_sel = [i for i in range(n_p) if x_opt[i] > 0.5]
    shoot_sel = [i for i in range(n_s) if x_opt[n_p + i] > 0.5]
    print(f'\n  MILP最优解: {len(photo_sel)}拍照 + {len(shoot_sel)}射击 = {len(photo_sel)+len(shoot_sel)}任务')
    print(f'  目标值 = {-result.fun:.2f} (拍照数+0.85×射击数)')
    print(f'  求解耗时: {t_milp:.2f}s')
    print(f'  求解器状态: {result.message}')
    print(f'  (这是真正的全局最优解, 不是启发式)')

    print(f'\n  拍照任务:')
    for pi in photo_sel:
        w = w_photo[pi]
        print(f'    {p_ids[w["target"]]} 时刻{w["time"]:.1f}s 距离{w["dist"]:.1f}m')
    print(f'  射击任务:')
    for si in shoot_sel:
        w = w_shoot[si]
        print(f'    {s_ids[w["target"]]} 时刻{w["time"]:.1f}s 距离{w["dist"]:.1f}m')
else:
    print(f'  MILP求解失败: {result.message}')
    photo_sel, shoot_sel = [], []

# ═══════════════════════════════════════════════
# 方法2: 当前代码的"拍照枚举+射击贪心" (混合启发式)
# ═══════════════════════════════════════════════
print('\n' + '='*70)
print('方法2: 当前代码方案 (拍照组合枚举+射击贪心, 混合启发式)')
print('='*70)

import itertools as it

t0 = time.time()
best_score = -1; best_ps = []; best_ss = []

# 贪心调度 (同 Q4_任务优化_完整求解.py)
def greedy_ps(photo_list, shoot_list):
    used_t = []; ps = []; ss = []; pa = {}
    pbt = {}; [pbt.setdefault(c['target'], []).append(c) for c in photo_list]
    for tid in sorted(pbt, key=lambda t: len(pbt[t])):
        if len(ps) >= 5: break
        for c in sorted(pbt[tid], key=lambda x: x['time']):
            if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_t):
                if tid in pa:
                    diff = abs(c['angle']-pa[tid])
                    if diff > 180: diff = 360 - diff
                    if diff < PHOTO_ANGLE_MIN: continue
                ps.append(c); used_t.append(c['time']); pa[tid] = c['angle']; break
    sbt = {}; [sbt.setdefault(c['target'], []).append(c) for c in shoot_list]
    for tid in sorted(sbt, key=lambda t: len(sbt[t])):
        if len(ss) >= 5: break
        for c in sorted(sbt[tid], key=lambda x: x['time']):
            if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_t):
                ss.append(c); used_t.append(c['time']); break
    return ps, ss

# 贪心初始解
greedy_ps, greedy_ss = greedy_ps(w_photo, w_shoot)
best_score = len(greedy_ps) + len(greedy_ss)
best_ps, best_ss = greedy_ps, greedy_ss

# 拍照枚举
p_by_target = {}; [p_by_target.setdefault(c['target'], []).append(c) for c in w_photo]
s_by_target = {}; [s_by_target.setdefault(c['target'], []).append(c) for c in w_shoot]
p_targets = sorted(p_by_target.keys())

for n_p in range(min(5, len(p_targets)) + 1):
    if n_p <= len(best_ps): continue
    improved = False
    for p_combo in it.combinations(p_targets, n_p):
        chosen_p = []; used_t = []
        for tid in p_combo:
            found = None
            for c in sorted(p_by_target[tid], key=lambda x: x['time']):
                if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_t):
                    ang_ok = True
                    for cp in chosen_p:
                        if cp['target'] == tid:
                            diff = abs(c['angle']-cp['angle'])
                            if diff > 180: diff = 360 - diff
                            if diff < PHOTO_ANGLE_MIN: ang_ok = False; break
                    if ang_ok: found = c; break
            if found is None: break
            chosen_p.append(found); used_t.append(found['time'])
        if len(chosen_p) < n_p: continue

        chosen_s = []
        for tid in sorted(s_by_target, key=lambda t: len(s_by_target[t])):
            if len(chosen_s) >= 5: break
            for c in sorted(s_by_target[tid], key=lambda x: x['time']):
                if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_t):
                    chosen_s.append(c); used_t.append(c['time']); break

        score = len(chosen_p) + len(chosen_s)
        if score > best_score:
            best_score = score; best_ps = chosen_p; best_ss = chosen_s; improved = True
    if not improved: break

t_heur = time.time() - t0

print(f'  混合启发式最优解: {len(best_ps)}拍照 + {len(best_ss)}射击 = {best_score}任务')
print(f'  搜索耗时: {t_heur:.2f}s')
print(f'  搜索策略: 枚举拍照组合 C({len(p_targets)},n_p) × 贪心填充射击')
print(f'  (这是启发式解, 不是全局最优的严格保证)')

# ═══════════════════════════════════════════════
# 对比
# ═══════════════════════════════════════════════
print('\n' + '='*70)
print('两种方法对比')
print('='*70)
print(f'  {"":25s} {"MILP(精确)":>15s} {"启发式":>15s}')
print(f'  {"拍照数":25s} {len(photo_sel):>15d} {len(best_ps):>15d}')
print(f'  {"射击数":25s} {len(shoot_sel):>15d} {len(best_ss):>15d}')
print(f'  {"总任务数":25s} {len(photo_sel)+len(shoot_sel):>15d} {best_score:>15d}')
print(f'  {"求解时间":25s} {t_milp:>14.2f}s {t_heur:>14.2f}s')
print(f'  {"全局最优保证":25s} {"是 (分支定界)":>15s} {"否 (启发式)":>15s}')
print(f'  {"最优性差距(gap)":25s} {"0%":>15s} {"未知":>15s}')

print('\n' + '='*70)
print('结论')
print('='*70)
milp_tasks = len(photo_sel) + len(shoot_sel)
if milp_tasks == best_score:
    print(f'  两种方法得到相同结果 ({milp_tasks}任务), 说明启发式对此算例已找到最优解.')
    print(f'  但 MILP 提供了严格的最优性证明 (gap=0), 这是启发式无法给出的.')
else:
    print(f'  MILP 找到 {milp_tasks}任务 > 启发式 {best_score}任务!')
    print(f'  启发式未能找到全局最优!')
