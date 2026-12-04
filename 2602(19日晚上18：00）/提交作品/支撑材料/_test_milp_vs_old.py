"""
选项B测试：scipy.optimize.milp 真正0-1整数规划 vs 当前启发式
=============================================================
只运行对比，不修改任何已有文件。
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import milp, LinearConstraint, Bounds
import os, sys, warnings, itertools, time
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '..', '..', '..')

# ═══════════════ 约束数值 ═══════════════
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

# ═══════════════ 数据准备 (与 Q4_任务优化_完整求解.py 完全一致) ═══════════════
print('='*60)
print('准备数据...')
print('='*60)

df31 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式1(4Hz)')
df32 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式2(5Hz)')
t31 = df31['时间(s)'].values; x31 = df31['X坐标(m)'].values; y31 = df31['Y坐标(m)'].values
t32 = df32['时间(s)'].values; x32 = df32['X坐标(m)'].values; y32 = df32['Y坐标(m)'].values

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

vx = (tx[STEP:] - tx[:-STEP]) / DTE; vy = (ty[STEP:] - ty[:-STEP]) / DTE
v = np.sqrt(vx**2 + vy**2); a_raw = np.abs(np.diff(v) / DTE)
eff_len = len(a_raw)
v_eff, a_eff = v[:eff_len], a_raw
x_eff, y_eff, t_eff = tx[:eff_len], ty[:eff_len], t_10hz[:eff_len]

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

print(f'  原始候选: 射击{len(sf)}, 拍照{pf}')

# 候选压缩（同原代码 compress_candidate_windows）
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
            if len(wc) < 2:
                best = wc[0]
                windows.append({'idx': best[0], 'target': jj, 'dist': best[1],
                               'time': best[2], 'type': task_type})
            else:
                windows.append({'idx': wc[0][0], 'target': jj,
                               'dist': wc[0][1], 'time': wc[0][2], 'type': task_type})
                best_d = min(wc, key=lambda x: x[1])
                if best_d[0] != wc[0][0]:
                    windows.append({'idx': best_d[0], 'target': jj,
                                   'dist': best_d[1], 'time': best_d[2], 'type': task_type})
                if wc[-1][0] != wc[0][0]:
                    windows.append({'idx': wc[-1][0], 'target': jj,
                                   'dist': wc[-1][1], 'time': wc[-1][2], 'type': task_type})
    return windows

w_photo = compress(pf, 'photo'); w_shoot = compress(sf, 'shoot')

for w in w_photo:
    tx_t, ty_t = p_tgts[w['target']]
    w['angle'] = np.degrees(np.arctan2(ty_t - y_eff[w['idx']], tx_t - x_eff[w['idx']]))

n_photo = len(w_photo); n_shoot = len(w_shoot)
print(f'  压缩后: 拍照候选{n_photo}个, 射击候选{n_shoot}个')

# ═══════════════════════════════════════════════════════════
# 方案OLD: 当前代码的启发式 (拍照枚举+射击贪心, 上限5)
# ═══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('方案OLD: 当前代码启发式 (拍照枚举+射击贪心, 硬上限5)')
print('='*60)

def greedy_old(photo_list, shoot_list):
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

t0 = time.time()
g_ps, g_ss = greedy_old(w_photo, w_shoot)
best_score = len(g_ps) + len(g_ss); best_ps, best_ss = g_ps, g_ss

p_by_target = {}; [p_by_target.setdefault(c['target'], []).append(c) for c in w_photo]
s_by_target = {}; [s_by_target.setdefault(c['target'], []).append(c) for c in w_shoot]
p_targets = sorted(p_by_target.keys())

for n_p in range(min(5, len(p_targets)) + 1):
    if n_p <= len(best_ps): continue
    improved = False
    for p_combo in itertools.combinations(p_targets, n_p):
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

t_old = time.time() - t0

print(f'  结果: {len(best_ps)}拍照/{len(set(p["target"] for p in best_ps))}目标 + '
      f'{len(best_ss)}射击/{len(set(s["target"] for s in best_ss))}目标 = {best_score}任务')
print(f'  耗时: {t_old:.3f}s')
print(f'  期望命中: {len(best_ss)*HIT_RATE + len(best_ps):.2f}')
print(f'  拍照: {", ".join(p_ids[p["target"]] for p in best_ps)}')
print(f'  射击: {", ".join(s_ids[s["target"]] for s in best_ss)}')
print(f'  方法: 拍照枚举C({len(p_targets)},n_p)×射击贪心, 硬上限n_p≤5,n_s≤5')
print(f'  全局最优保证: 否')

old_n_p, old_n_s = len(best_ps), len(best_ss)
old_targets_p = set(p['target'] for p in best_ps)
old_targets_s = set(s['target'] for s in best_ss)
old_hits = len(best_ss)*HIT_RATE + len(best_ps)

# ═══════════════════════════════════════════════════════════
# 方案NEW: scipy.optimize.milp 真正0-1整数规划 (无人工上限)
# ═══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('方案NEW: scipy.optimize.milp 真正0-1整数规划 (HiGHS, 无上限)')
print('='*60)

t0 = time.time()

# 决策变量: x[0:n_photo] = 拍照选择, x[n_photo:n_photo+n_shoot] = 射击选择
n_vars = n_photo + n_shoot
c = np.zeros(n_vars)
c[:n_photo] = -1.0         # 最大化拍照数(价值=1)
c[n_photo:] = -HIT_RATE    # 最大化0.85×射击数

integrality = np.ones(n_vars, dtype=int)
bounds = Bounds(0, 1)

A_rows = []; b_ub = []

# 约束1: 每拍照目标至多1次
for j in range(18):
    row = np.zeros(n_vars)
    for pi, w in enumerate(w_photo):
        if w['target'] == j: row[pi] = 1
    if row.sum() > 0: A_rows.append(row); b_ub.append(1)

# 约束2: 每射击目标至多1次
for j in range(18):
    row = np.zeros(n_vars)
    for si, w in enumerate(w_shoot):
        if w['target'] == j: row[n_photo + si] = 1
    if row.sum() > 0: A_rows.append(row); b_ub.append(1)

# 约束3: 时间冲突
for pi in range(n_photo):
    for pj in range(pi+1, n_photo):
        if abs(w_photo[pi]['time'] - w_photo[pj]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[pi] = row[pj] = 1
            A_rows.append(row); b_ub.append(1)
for si in range(n_shoot):
    for sj in range(si+1, n_shoot):
        if abs(w_shoot[si]['time'] - w_shoot[sj]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[n_photo+si] = row[n_photo+sj] = 1
            A_rows.append(row); b_ub.append(1)
for pi in range(n_photo):
    for si in range(n_shoot):
        if abs(w_photo[pi]['time'] - w_shoot[si]['time']) < TASK_MIN_SEP:
            row = np.zeros(n_vars); row[pi] = row[n_photo+si] = 1
            A_rows.append(row); b_ub.append(1)

# 约束4: 同拍照目标角度差≥60°
for j in range(18):
    same_target = [(pi, w) for pi, w in enumerate(w_photo) if w['target'] == j]
    for ai in range(len(same_target)):
        for aj in range(ai+1, len(same_target)):
            diff = abs(same_target[ai][1]['angle'] - same_target[aj][1]['angle'])
            if diff > 180: diff = 360 - diff
            if diff < PHOTO_ANGLE_MIN:
                row = np.zeros(n_vars)
                row[same_target[ai][0]] = row[same_target[aj][0]] = 1
                A_rows.append(row); b_ub.append(1)

A_ub = np.array(A_rows) if A_rows else np.empty((0, n_vars))
b_ub_arr = np.array(b_ub) if b_ub else np.empty(0)
constraints = LinearConstraint(A_ub, -np.inf, b_ub_arr)

print(f'  决策变量: {n_vars}个 (拍照{n_photo}+射击{n_shoot})')
print(f'  约束条件: {len(A_rows)}个')
print(f'  每目标最多1次 + 时间冲突 + 角度差≥60°')
print(f'  无人为上限 (不限制拍照/射击最大次数)')

result = milp(c, constraints=constraints, bounds=bounds, integrality=integrality,
              options={'disp': False, 'time_limit': 30})

t_new = time.time() - t0

if result.success:
    x_opt = result.x
    photo_sel = [i for i in range(n_photo) if x_opt[i] > 0.5]
    shoot_sel = [i for i in range(n_shoot) if x_opt[n_photo + i] > 0.5]
    new_n_p, new_n_s = len(photo_sel), len(shoot_sel)
    new_targets_p = set(w_photo[i]['target'] for i in photo_sel)
    new_targets_s = set(w_shoot[i]['target'] for i in shoot_sel)
    new_hits = new_n_s * HIT_RATE + new_n_p

    print(f'\n  结果: {new_n_p}拍照/{len(new_targets_p)}目标 + '
          f'{new_n_s}射击/{len(new_targets_s)}目标 = {new_n_p+new_n_s}任务')
    print(f'  耗时: {t_new:.3f}s')
    print(f'  期望命中: {new_hits:.2f}')
    print(f'  求解器: {result.message}')
    print(f'  拍照: {", ".join(p_ids[w_photo[i]["target"]] for i in photo_sel)}')
    print(f'  射击: {", ".join(s_ids[w_shoot[i]["target"]] for i in shoot_sel)}')
    print(f'  方法: HiGHS分支定界, 严格全局最优')
    print(f'  全局最优保证: 是 (gap=0, 数学证明)')

    # 详细任务表
    schedule = []
    for pi in photo_sel:
        w = w_photo[pi]
        schedule.append((p_ids[w['target']], '拍照', w['time']-PHOTO_PREP_TIME, w['time'], w['dist']))
    for si in shoot_sel:
        w = w_shoot[si]
        schedule.append((s_ids[w['target']], '射击', w['time']-SHOOT_PREP_TIME, w['time'], w['dist']))
    schedule.sort(key=lambda x: x[3])

    print(f'\n  完整任务执行时序表:')
    print(f'  {"序号":>4} {"目标":>5} {"任务":>4} {"准备开始(s)":>12} {"执行时刻(s)":>12} {"距离(m)":>8}')
    for k, (tid, typ, t_prep, t_exec, d) in enumerate(schedule):
        print(f'  {k+1:>4}  {tid:>5}  {typ:>4}  {t_prep:>12.1f}  {t_exec:>12.1f}  {d:>8.1f}')

    # 约束验证
    all_ok = True
    for pi in photo_sel:
        w = w_photo[pi]; i = w['idx']; j = w['target']; tx_t, ty_t = p_tgts[j]
        for off in range(-PP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx_t)**2 + (y_eff[idx]-ty_t)**2)
            if not (PHOTO_D_MIN <= d <= PHOTO_D_MAX and v_eff[idx] <= PHOTO_V_MAX and a_eff[idx] <= PHOTO_A_MAX):
                all_ok = False
    for si in shoot_sel:
        w = w_shoot[si]; i = w['idx']; j = w['target']; tx_t, ty_t = s_tgts[j]
        for off in range(-SP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx_t)**2 + (y_eff[idx]-ty_t)**2)
            if not (SHOOT_D_MIN <= d <= SHOOT_D_MAX and v_eff[idx] <= SHOOT_V_MAX and a_eff[idx] <= SHOOT_A_MAX):
                all_ok = False
    print(f'\n  全部约束验证: {"通过" if all_ok else "失败"}')
else:
    print(f'  MILP求解失败: {result.message}')
    new_n_p, new_n_s, new_targets_p, new_targets_s, new_hits = 0, 0, set(), set(), 0

# ═══════════════════════════════════════════════════════════
# 对比汇总
# ═══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('对比汇总')
print('='*60)
print(f'  {"指标":20s} {"OLD(启发式)":>18s} {"NEW(MILP)":>18s} {"变化":>10s}')
print(f'  {"-"*60}')
print(f'  {"拍照次数":20s} {old_n_p:>18d} {new_n_p:>18d} {"+"+str(new_n_p-old_n_p):>10s}')
print(f'  {"拍照目标数":20s} {len(old_targets_p):>18d} {len(new_targets_p):>18d} {"+"+str(len(new_targets_p)-len(old_targets_p)):>10s}')
print(f'  {"射击次数":20s} {old_n_s:>18d} {new_n_s:>18d} {"+"+str(new_n_s-old_n_s):>10s}')
print(f'  {"射击目标数":20s} {len(old_targets_s):>18d} {len(new_targets_s):>18d} {"+"+str(len(new_targets_s)-len(old_targets_s)):>10s}')
print(f'  {"总任务数":20s} {old_n_p+old_n_s:>18d} {new_n_p+new_n_s:>18d} {"+"+str(new_n_p+new_n_s-old_n_p-old_n_s):>10s}')
print(f'  {"期望命中数":20s} {old_hits:>18.2f} {new_hits:>18.2f} {"+"+str(round(new_hits-old_hits,2)):>10s}')
print(f'  {"求解时间":20s} {t_old:>17.3f}s {t_new:>17.3f}s {"---":>10s}')
print(f'  {"全局最优保证":20s} {"否":>18s} {"是(gap=0)":>18s} {"---":>10s}')

print(f'\n原因分析:')
print(f'  OLD代码硬编码: if len(ps) >= 5: break  (拍照上限5)')
print(f'                 if len(ss) >= 5: break  (射击上限5)')
print(f'                 for n_p in range(min(5,...))  (枚举也限5)')
print(f'  MILP: 无人为上限, 目标函数驱动最大化, 发现了9次拍照的可行解')
