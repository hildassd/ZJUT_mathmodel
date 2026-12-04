import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import os, sys, warnings, itertools, time
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 14, 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '..', '..', '..')
OUT = os.path.join(BASE, 'figures')
os.makedirs(OUT, exist_ok=True)

# ========== 题目约束数值 ==========
SHOOT_D_MIN, SHOOT_D_MAX = 5.0, 30.0
SHOOT_V_MAX, SHOOT_A_MAX = 2.0, 1.5
SHOOT_PREP_TIME = 1.5
PHOTO_D_MIN, PHOTO_D_MAX = 10.0, 40.0
PHOTO_V_MAX, PHOTO_A_MAX = 1.5, 1.5
PHOTO_PREP_TIME = 0.5
PHOTO_ANGLE_MIN = 60.0
HIT_RATE = 0.85
TASK_MIN_SEP = 1.5   # 最小任务间隔(s)
STEP = 3              # 等效步长
DTE = STEP * 0.1      # 等效时间步长

# ======================== Q3 10Hz融合轨迹 ========================
def generate_q3_10hz_trajectory(sigma_pos=4):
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
    xs = gaussian_filter1d(x_all, sigma=sigma_pos); ys = gaussian_filter1d(y_all, sigma=sigma_pos)
    ts = max(t31.min(), t32a.min()); te = min(t31.max(), t32a.max())
    t_10hz = np.arange(ts, te, 0.1)
    traj_x = np.interp(t_10hz, t_all, xs); traj_y = np.interp(t_10hz, t_all, ys)
    print(f'  [Q3轨迹] {len(t_10hz)}点, t=[{t_10hz[0]:.1f},{t_10hz[-1]:.1f}]s, Δt_sp={dt_sp:.2f}s')
    return t_10hz, traj_x, traj_y, t31, x31, y31

# ======================== 运动学计算 ========================
def compute_kinematics(t_10hz, traj_x, traj_y, step=STEP):
    dte = step * 0.1
    vx = (traj_x[step:] - traj_x[:-step]) / dte
    vy = (traj_y[step:] - traj_y[:-step]) / dte
    v = np.sqrt(vx**2 + vy**2)
    a_raw = np.abs(np.diff(v) / dte)
    eff_len = len(a_raw)
    return v[:eff_len], a_raw, traj_x[:eff_len], traj_y[:eff_len], t_10hz[:eff_len]

# ======================== 全量约束扫描 ========================
def full_constraint_scan(t_eff, x_eff, y_eff, v_eff, a_eff, s_tgts, p_tgts):
    SP = int(np.ceil(SHOOT_PREP_TIME / DTE))
    PP = int(np.ceil(PHOTO_PREP_TIME / DTE))
    sf, pf = [], []

    for i in range(SP, len(v_eff)):
        for j, (tx, ty) in enumerate(s_tgts):
            ok = True
            for off in range(-SP, 1):
                idx = i + off
                d = np.sqrt((x_eff[idx]-tx)**2 + (y_eff[idx]-ty)**2)
                if not (SHOOT_D_MIN <= d <= SHOOT_D_MAX and v_eff[idx] <= SHOOT_V_MAX and a_eff[idx] <= SHOOT_A_MAX):
                    ok = False; break
            if ok: sf.append((i, j, np.sqrt((x_eff[i]-tx)**2+(y_eff[i]-ty)**2), t_eff[i]))
        for j, (tx, ty) in enumerate(p_tgts):
            ok = True
            for off in range(-PP, 1):
                idx = i + off
                d = np.sqrt((x_eff[idx]-tx)**2 + (y_eff[idx]-ty)**2)
                if not (PHOTO_D_MIN <= d <= PHOTO_D_MAX and v_eff[idx] <= PHOTO_V_MAX and a_eff[idx] <= PHOTO_A_MAX):
                    ok = False; break
            if ok: pf.append((i, j, np.sqrt((x_eff[i]-tx)**2+(y_eff[i]-ty)**2), t_eff[i]))
    return sf, pf

# ======================== 候选窗口压缩 ========================
def compress_candidate_windows(candidates, task_type, tgts, x_eff, y_eff):
    """将连续可行点合并为时间窗，每窗保留: 最早/距离最优/稳定最优/区间端点"""
    if len(candidates) == 0:
        return []

    # 按(target, time_idx)排序
    groups = {}
    for c in candidates:
        i, j, d, ti = c
        if j not in groups:
            groups[j] = []
        groups[j].append((i, d, ti))

    windows = []
    for j, cands in groups.items():
        cands.sort(key=lambda x: x[0])
        # 合并连续索引
        runs = []
        run_start = cands[0]
        prev_i = cands[0][0]
        for c in cands[1:]:
            if c[0] - prev_i > 2:  # 间隔>2个采样点则断窗
                runs.append((run_start[0], cands[cands.index(c)-1][0], j))
                run_start = c
            prev_i = c[0]
        runs.append((run_start[0], cands[-1][0], j))

        for i_start, i_end, jj in runs:
            # 每窗选取代表性时刻
            window_cands = [c for c in cands if i_start <= c[0] <= i_end]
            if len(window_cands) < 2:
                best = window_cands[0]
                windows.append({'idx': best[0], 'target': jj, 'dist': best[1],
                               'time': best[2], 'type': task_type})
            else:
                # 最早可行
                windows.append({'idx': window_cands[0][0], 'target': jj,
                               'dist': window_cands[0][1], 'time': window_cands[0][2],
                               'type': task_type})
                # 距离最优
                best_d = min(window_cands, key=lambda x: x[1])
                if best_d[0] != window_cands[0][0]:
                    windows.append({'idx': best_d[0], 'target': jj,
                                   'dist': best_d[1], 'time': best_d[2], 'type': task_type})
                # 区间末尾
                if window_cands[-1][0] != window_cands[0][0]:
                    windows.append({'idx': window_cands[-1][0], 'target': jj,
                                   'dist': window_cands[-1][1], 'time': window_cands[-1][2],
                                   'type': task_type})
    return windows

# ======================== 0-1整数规划（scipy.optimize.milp, HiGHS分支定界）======
from scipy.optimize import milp, LinearConstraint, Bounds

def solve_milp(w_photo, w_shoot, p_tgts, x_eff, y_eff):
    """
    使用 scipy.optimize.milp (HiGHS求解器) 求解真正的0-1整数规划
    - 分支定界+割平面, 严格全局最优 (gap=0)
    - 决策变量: 拍照候选 + 射击候选 (全部0-1)
    - 约束: 每目标≤1次 + 时间冲突 + 角度差≥60°
    - 目标: max(拍照数 + 0.85×射击数)
    """
    # 为每个候选计算角度
    photo_cands = []
    for w in w_photo:
        j = w['target']; tx, ty = p_tgts[j]
        ang = np.degrees(np.arctan2(ty - y_eff[w['idx']], tx - x_eff[w['idx']]))
        photo_cands.append({**w, 'angle': ang})

    shoot_cands = [{**w} for w in w_shoot]

    n_photo = len(photo_cands); n_shoot = len(shoot_cands)
    n_vars = n_photo + n_shoot
    print(f'  [MILP] 决策变量: {n_vars}个 (拍照{n_photo}+射击{n_shoot})')

    # 目标系数: 最大化拍照数+0.85×射击数 → 最小化负数
    c = np.zeros(n_vars)
    c[:n_photo] = -1.0
    c[n_photo:] = -HIT_RATE

    # 所有变量0-1整数
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(0, 1)

    A_rows = []; b_ub = []

    # 约束1: 每拍照目标至多1次
    for j in range(18):
        row = np.zeros(n_vars)
        for pi, w in enumerate(photo_cands):
            if w['target'] == j: row[pi] = 1
        if row.sum() > 0: A_rows.append(row); b_ub.append(1)

    # 约束2: 每射击目标至多1次
    for j in range(18):
        row = np.zeros(n_vars)
        for si, w in enumerate(shoot_cands):
            if w['target'] == j: row[n_photo + si] = 1
        if row.sum() > 0: A_rows.append(row); b_ub.append(1)

    # 约束3: 时间冲突 (<1.5s不能同时选)
    for pi in range(n_photo):
        for pj in range(pi+1, n_photo):
            if abs(photo_cands[pi]['time'] - photo_cands[pj]['time']) < TASK_MIN_SEP:
                row = np.zeros(n_vars); row[pi] = row[pj] = 1
                A_rows.append(row); b_ub.append(1)
    for si in range(n_shoot):
        for sj in range(si+1, n_shoot):
            if abs(shoot_cands[si]['time'] - shoot_cands[sj]['time']) < TASK_MIN_SEP:
                row = np.zeros(n_vars); row[n_photo+si] = row[n_photo+sj] = 1
                A_rows.append(row); b_ub.append(1)
    for pi in range(n_photo):
        for si in range(n_shoot):
            if abs(photo_cands[pi]['time'] - shoot_cands[si]['time']) < TASK_MIN_SEP:
                row = np.zeros(n_vars); row[pi] = row[n_photo+si] = 1
                A_rows.append(row); b_ub.append(1)

    # 约束4: 同拍照目标角度差≥60°
    for j in range(18):
        same_tgt = [(pi, w) for pi, w in enumerate(photo_cands) if w['target'] == j]
        for ai in range(len(same_tgt)):
            for aj in range(ai+1, len(same_tgt)):
                diff = abs(same_tgt[ai][1]['angle'] - same_tgt[aj][1]['angle'])
                if diff > 180: diff = 360 - diff
                if diff < PHOTO_ANGLE_MIN:
                    row = np.zeros(n_vars)
                    row[same_tgt[ai][0]] = row[same_tgt[aj][0]] = 1
                    A_rows.append(row); b_ub.append(1)

    print(f'  [MILP] 约束条件: {len(A_rows)}个')

    A_ub = np.array(A_rows) if A_rows else np.empty((0, n_vars))
    constraints = LinearConstraint(A_ub, -np.inf, np.array(b_ub))

    result = milp(c, constraints=constraints, bounds=bounds, integrality=integrality,
                  options={'disp': False, 'time_limit': 30})

    if not result.success:
        print(f'  [MILP] 求解失败: {result.message}')
        return {'n_shoot': 0, 'n_photo': 0, 'score': 0, 'photos': [], 'shoots': []}

    x_opt = result.x
    photo_sel = [i for i in range(n_photo) if x_opt[i] > 0.5]
    shoot_sel = [i for i in range(n_shoot) if x_opt[n_photo + i] > 0.5]

    ps_final = [photo_cands[i] for i in photo_sel]
    ss_final = [shoot_cands[i] for i in shoot_sel]

    print(f'  [MILP] 全局最优解: {len(ps_final)}拍照+{len(ss_final)}射击='
          f'{len(ps_final)+len(ss_final)}任务 (gap=0, {result.message})')
    return {'n_shoot': len(ss_final), 'n_photo': len(ps_final),
            'score': len(ps_final)+len(ss_final),
            'photos': ps_final, 'shoots': ss_final}

def greedy_schedule(photo_cands, shoot_cands, p_tgts, x_eff, y_eff):
    """拍照优先贪心调度（作为IP的基准对比）"""
    used_times = []; ps = []; ss = []; pa = {}

    def time_ok(t):
        return all(abs(t - ut) >= TASK_MIN_SEP for ut in used_times)

    # 确保拍照候选有角度字段
    for c in photo_cands:
        if 'angle' not in c:
            tx, ty = p_tgts[c['target']]
            c['angle'] = np.degrees(np.arctan2(ty - y_eff[c['idx']], tx - x_eff[c['idx']]))

    # Phase 1: 稀有目标优先拍照
    p_by_target = {}
    for c in photo_cands:
        p_by_target.setdefault(c['target'], []).append(c)
    for tid in sorted(p_by_target, key=lambda t: len(p_by_target[t])):
        if len(ps) >= 5: break
        for c in sorted(p_by_target[tid], key=lambda x: x['time']):
            if time_ok(c['time']):
                if tid in pa:
                    diff = abs(c['angle'] - pa[tid])
                    if diff > 180: diff = 360 - diff
                    if diff < PHOTO_ANGLE_MIN: continue
                ps.append(c); used_times.append(c['time'])
                pa[tid] = c['angle']; break

    # Phase 2: 射击（优先不同目标）
    s_by_target = {}
    for c in shoot_cands:
        s_by_target.setdefault(c['target'], []).append(c)
    for tid in sorted(s_by_target, key=lambda t: len(s_by_target[t])):
        if len(ss) >= 5: break
        for c in sorted(s_by_target[tid], key=lambda x: x['time']):
            if time_ok(c['time']):
                ss.append(c); used_times.append(c['time']); break

    return ps, ss

def random_strategy(photo_cands, shoot_cands, n_trials=100):
    """随机策略基准（100次独立试验）"""
    np.random.seed(42)
    results = []
    for _ in range(n_trials):
        shuffled_p = photo_cands.copy(); np.random.shuffle(shuffled_p)
        shuffled_s = shoot_cands.copy(); np.random.shuffle(shuffled_s)
        used_times = []; ps = []; ss = []
        for c in shuffled_p:
            if len(ps) >= 5: break
            if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_times):
                ps.append(c); used_times.append(c['time'])
        for c in shuffled_s:
            if len(ss) >= 5: break
            if all(abs(c['time']-ut) >= TASK_MIN_SEP for ut in used_times):
                ss.append(c); used_times.append(c['time'])
        results.append(len(ps) + len(ss))
    return np.mean(results), np.std(results)

# ======================== 约束验证 ========================
def verify_all(ps, ss, p_tgts, s_tgts, x_eff, y_eff, v_eff, a_eff, p_ids, s_ids):
    SP = int(np.ceil(SHOOT_PREP_TIME / DTE)); PP = int(np.ceil(PHOTO_PREP_TIME / DTE))
    all_ok = True
    for p in ps:
        i, j = p['idx'], p['target']; tx, ty = p_tgts[j]
        for off in range(-PP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx)**2 + (y_eff[idx]-ty)**2)
            if not (PHOTO_D_MIN <= d <= PHOTO_D_MAX and v_eff[idx] <= PHOTO_V_MAX and a_eff[idx] <= PHOTO_A_MAX):
                all_ok = False; break
    for s in ss:
        i, j = s['idx'], s['target']; tx, ty = s_tgts[j]
        for off in range(-SP, 1):
            idx = i + off
            d = np.sqrt((x_eff[idx]-tx)**2 + (y_eff[idx]-ty)**2)
            if not (SHOOT_D_MIN <= d <= SHOOT_D_MAX and v_eff[idx] <= SHOOT_V_MAX and a_eff[idx] <= SHOOT_A_MAX):
                all_ok = False; break
    return all_ok

# ======================== 可视化 ========================
def plot_targets(tx, ty, shoot_df, photo_df):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.plot(tx, ty, 'k-', lw=1, alpha=0.6, label='机器人轨迹 (Q3 10Hz)')
    ax.scatter(shoot_df['X坐标(m)'], shoot_df['Y坐标(m)'], c='red', marker='^', s=100, label='射击目标(18)', zorder=5)
    ax.scatter(photo_df['X坐标(m)'], photo_df['Y坐标(m)'], c='blue', marker='s', s=100, label='拍照目标(18)', zorder=5)
    for _, row in shoot_df.iterrows():
        ax.annotate(row['编号'], (row['X坐标(m)'], row['Y坐标(m)']), xytext=(5,5), textcoords='offset points', fontsize=12)
    for _, row in photo_df.iterrows():
        ax.annotate(row['编号'], (row['X坐标(m)'], row['Y坐标(m)']), xytext=(5,-10), textcoords='offset points', fontsize=12, color='blue')
    ax.set_xlabel('X坐标 (m)'); ax.set_ylabel('Y坐标 (m)')
    ax.legend(fontsize=15); ax.axis('equal')
    fig.savefig(os.path.join(OUT, 'fig1_q4_targets.png'), facecolor='white'); plt.close()
    print('  [图1] fig1_q4_targets.png')

def plot_distance_heatmap(t_10hz, x_10hz, y_10hz, shoot_df):
    fig, ax = plt.subplots(figsize=(14, 6))
    s_tgts = shoot_df[['X坐标(m)', 'Y坐标(m)']].values
    dists = []
    for i in range(0, len(x_10hz), 5):
        d_row = [np.sqrt((x_10hz[i]-tx)**2 + (y_10hz[i]-ty)**2) for tx, ty in s_tgts]
        dists.append(d_row)
    im = ax.imshow(np.array(dists).T, aspect='auto', cmap='RdYlGn_r',
                    extent=[t_10hz[0], t_10hz[-1], 0, len(s_tgts)], origin='lower', vmin=0, vmax=80)
    ax.set_xlabel('时间 (s)'); ax.set_ylabel('射击目标序号')
    plt.colorbar(im, ax=ax, label='距离 (m)')
    fig.savefig(os.path.join(OUT, 'fig2_q4_distance_heatmap.png'), facecolor='white'); plt.close()
    print('  [图2] fig2_q4_distance_heatmap.png')

def plot_feasible_windows(photo_windows, shoot_windows, t_min):
    """图3: 可行时间窗甘特图"""
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = {'photo': '#2196F3', 'shoot': '#F44336'}
    y_ticks, y_labels = [], []

    y = 0
    for j in range(18):
        pw = [w for w in photo_windows if w['target'] == j]
        if pw:
            y_labels.append(f'P{j+1:02d}'); y_ticks.append(y)
            for w in pw:
                ax.barh(y, 0.3, left=w['time'] - t_min, height=0.6,
                        color=colors['photo'], alpha=0.4)
            y += 1

    y_sep = y
    for j in range(18):
        sw = [w for w in shoot_windows if w['target'] == j]
        if sw:
            y_labels.append(f'S{j+1:02d}'); y_ticks.append(y)
            for w in sw:
                ax.barh(y, 0.3, left=w['time'] - t_min, height=0.6,
                        color=colors['shoot'], alpha=0.4)
            y += 1

    ax.set_yticks(y_ticks); ax.set_yticklabels(y_labels, fontsize=12)
    ax.set_xlabel('相对时间 (s)')
    legend_el = [Patch(facecolor='#2196F3', alpha=0.5, label='拍照候选窗'),
                 Patch(facecolor='#F44336', alpha=0.5, label='射击候选窗')]
    ax.legend(handles=legend_el, loc='upper right')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig3_q4_feasible_windows.png'), facecolor='white')
    plt.close()
    print('  [图3] fig3_q4_feasible_windows.png')

def plot_schedule_gantt(schedule, t_min):
    """图4: 最终调度甘特图"""
    fig, ax = plt.subplots(figsize=(16, 6))
    colors = {'拍照': '#2196F3', '射击': '#F44336'}
    y_labels, y_positions = [], []

    for k, (tid, typ, t_prep, t_exec, d) in enumerate(schedule):
        y = k
        y_labels.append(f'{tid}({typ})'); y_positions.append(y)
        ax.barh(y, t_exec - t_prep, left=t_prep - t_min, height=0.6,
                color=colors[typ], alpha=0.3, edgecolor='none')
        ax.plot(t_exec - t_min, y, 'o', color=colors[typ], markersize=8,
                markeredgecolor='white', markeredgewidth=0.5)
        ax.text(t_exec - t_min + 5, y, f'{t_exec:.1f}s', va='center', fontsize=13)

    legend_el = [Patch(facecolor='#2196F3', alpha=0.5, label='拍照 (含准备)'),
                 Patch(facecolor='#F44336', alpha=0.5, label='射击 (含准备)')]
    ax.legend(handles=legend_el, loc='upper right', fontsize=14)
    ax.set_yticks(y_positions); ax.set_yticklabels(y_labels, fontsize=14)
    ax.set_xlabel('相对时间 (s)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig4_q4_schedule_gantt.png'), facecolor='white')
    plt.close()
    print('  [图4] fig4_q4_schedule_gantt.png')

# ======================== 主流程 ========================
if __name__ == '__main__':
    t0 = time.time()
    print('=' * 60)
    print('Q4：射击与拍照任务优化调度 (main2: 候选压缩+0-1IP+贪心/随机基准)')
    print('=' * 60)

    # 加载目标
    shoot_df = pd.read_excel(os.path.join(DATA, '附件4.xlsx'), sheet_name='射击目标')
    photo_df = pd.read_excel(os.path.join(DATA, '附件4.xlsx'), sheet_name='拍照目标')
    s_tgts = shoot_df[['X坐标(m)', 'Y坐标(m)']].values; s_ids = shoot_df['编号'].values
    p_tgts = photo_df[['X坐标(m)', 'Y坐标(m)']].values; p_ids = photo_df['编号'].values
    print(f'射击目标: {len(s_tgts)}个, 拍照目标: {len(p_tgts)}个')

    # Step 1: Q3 10Hz轨迹
    print('\n[Step 1] 生成Q3 10Hz融合轨迹')
    t10, tx, ty, t31, x31, y31 = generate_q3_10hz_trajectory(sigma_pos=4)

    # Step 2: 运动学
    print('\n[Step 2] 等效步长运动学 (step=3, dteff=0.3s)')
    v_eff, a_eff, x_eff, y_eff, t_eff = compute_kinematics(t10, tx, ty)
    print(f'  v中位数={np.median(v_eff):.2f}m/s, a中位数={np.median(a_eff):.2f}m/s^2')
    print(f'  v≤2: {100*(v_eff<=2).sum()/len(v_eff):.1f}%, a≤1.5: {100*(a_eff<=1.5).sum()/len(a_eff):.1f}%')

    # Step 3: 全量约束扫描
    print('\n[Step 3] 全量约束扫描')
    sf, pf = full_constraint_scan(t_eff, x_eff, y_eff, v_eff, a_eff, s_tgts, p_tgts)
    print(f'  射击候选: {len(sf)}, 拍照候选: {len(pf)}')

    # Step 4: 候选窗口压缩
    print('\n[Step 4] 候选窗口压缩')
    w_photo = compress_candidate_windows(pf, 'photo', p_tgts, x_eff, y_eff)
    w_shoot = compress_candidate_windows(sf, 'shoot', s_tgts, x_eff, y_eff)
    print(f'  拍照候选窗: {len(w_photo)}个 (压缩比 {len(pf)/max(len(w_photo),1):.1f}:1)')
    print(f'  射击候选窗: {len(w_shoot)}个 (压缩比 {len(sf)/max(len(w_shoot),1):.1f}:1)')

    # Step 5: 0-1整数规划
    print('\n[Step 5] 0-1整数规划求解（scipy.optimize.milp, HiGHS分支定界）')
    ip_sol = solve_milp(w_photo, w_shoot, p_tgts, x_eff, y_eff)

    # Step 6: 贪心基准
    print('\n[Step 6] 贪心调度基准')
    g_ps, g_ss = greedy_schedule(w_photo, w_shoot, p_tgts, x_eff, y_eff)
    print(f'  贪心: {len(g_ps)}拍照+{len(g_ss)}射击={len(g_ps)+len(g_ss)}任务')

    # Step 7: 随机策略基准
    print('\n[Step 7] 随机策略基准 (100次)')
    rand_mean, rand_std = random_strategy(w_photo, w_shoot, 100)
    print(f'  随机: {rand_mean:.1f}±{rand_std:.1f}任务 (均值±std)')

    # Step 8: 约束验证
    print('\n[Step 8] 约束验证')
    ps_final = ip_sol['photos']; ss_final = ip_sol['shoots']
    ok = verify_all(ps_final, ss_final, p_tgts, s_tgts, x_eff, y_eff, v_eff, a_eff, p_ids, s_ids)

    # ── 最终结果 ──
    n_p_tgts = len(set(p['target'] for p in ps_final))
    n_s_tgts = len(set(s['target'] for s in ss_final))
    expected_hits = len(ss_final) * HIT_RATE + len(ps_final)
    elapsed = time.time() - t0

    print(f'\n{"=" * 60}')
    print('Q4 最终结果')
    print(f'{"=" * 60}')
    print(f'  拍照: {len(ps_final)}次 / {n_p_tgts}个不同目标')
    for p in ps_final:
        ang = p.get('angle', 0)
        print(f'    {p_ids[p["target"]]} 时刻{p["time"]:.1f}s 距离{p["dist"]:.1f}m 角度{ang:.0f}°')
    print(f'  射击: {len(ss_final)}次 / {n_s_tgts}个不同目标')
    for s in ss_final:
        print(f'    {s_ids[s["target"]]} 时刻{s["time"]:.1f}s 距离{s["dist"]:.1f}m')
    print(f'  期望命中数: {expected_hits:.2f} (拍照{len(ps_final)}+射击{len(ss_final)}×0.85)')
    print(f'  约束验证: {"通过" if ok else "失败"}')
    print(f'  方法对比: IP={len(ps_final)+len(ss_final)}, 贪心={len(g_ps)+len(g_ss)}, 随机={rand_mean:.1f}±{rand_std:.1f}')
    print(f'  计算耗时: {elapsed:.1f}s')

    # 构建完整时序表
    schedule = []
    for p in ps_final:
        schedule.append((p_ids[p['target']], '拍照', p['time'] - PHOTO_PREP_TIME, p['time'], p['dist']))
    for s in ss_final:
        schedule.append((s_ids[s['target']], '射击', s['time'] - SHOOT_PREP_TIME, s['time'], s['dist']))
    schedule.sort(key=lambda x: x[3])

    print(f'\n完整任务执行时序表:')
    print(f'{"序号":>4} {"目标":>5} {"任务":>4} {"准备开始(s)":>12} {"执行时刻(s)":>12} {"距离(m)":>8}')
    t_ref = schedule[0][2]
    for k, (tid, typ, t_prep, t_exec, d) in enumerate(schedule):
        print(f'{k+1:>4}  {tid:>5}  {typ:>4}  {t_prep:>12.1f}  {t_exec:>12.1f}  {d:>8.1f}')

    # 输出CSV
    df_out = pd.DataFrame(schedule, columns=['目标编号', '任务类型', '准备开始时刻(s)', '执行时刻(s)', '距离(m)'])
    df_out.insert(0, '序号', range(1, len(df_out) + 1))
    csv_path = os.path.join(BASE, 'q4_task_schedule.csv')
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n  任务时序表已保存至: {csv_path}')

    # 可视化
    print('\n[可视化]')
    plot_targets(tx, ty, shoot_df, photo_df)
    plot_distance_heatmap(t10, tx, ty, shoot_df)
    plot_feasible_windows(w_photo, w_shoot, t_eff[0])
    plot_schedule_gantt(schedule, t_ref)
    print(f'\n全部图片已保存至: {OUT}')
    print('Q4 求解完毕。')
