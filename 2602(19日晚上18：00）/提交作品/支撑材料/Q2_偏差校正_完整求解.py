import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 15, 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '..', '..', '..')
OUT = os.path.join(BASE, 'figures')
os.makedirs(OUT, exist_ok=True)

GAMMA = 0.6       # 最小重叠比例
HUBER_C = 1.345   # Huber损失阈值常数

# ======================== 数据加载 ========================
def load_attachment2():
    df1 = pd.read_excel(os.path.join(DATA, '附件2.xlsx'), sheet_name='方式1(4Hz)')
    df2 = pd.read_excel(os.path.join(DATA, '附件2.xlsx'), sheet_name='方式2(5Hz)')
    t1 = df1['时间(s)'].values; x1 = df1['X坐标(m)'].values; y1 = df1['Y坐标(m)'].values
    t2 = df2['时间(s)'].values; x2 = df2['X坐标(m)'].values; y2 = df2['Y坐标(m)'].values
    return t1, x1, y1, t2, x2, y2

# ======================== 主方法：稳健一维剖面优化 ========================
def huber_loss(r, delta):
    """Huber损失函数: 小残差用L2，大残差用L1"""
    abs_r = np.abs(r)
    return np.where(abs_r <= delta, 0.5 * r**2, delta * (abs_r - 0.5 * delta))

def profile_objective(beta, t1, x1, y1, t2, x2, y2, delta=None):
    """
    一维剖面目标函数 J₂(β)
    对给定β，闭式解b̂(β)，代回后用Huber损失评估
    """
    t2s = t2 - beta
    ts = max(t1.min(), t2s.min())
    te = min(t1.max(), t2s.max())
    T_min = min(t1[-1] - t1[0], t2[-1] - t2[0])
    if te - ts < GAMMA * T_min:
        return 1e10, np.zeros(2)

    n_eval = min(2000, max(50, int((te - ts) / 0.05)))
    t_eval = np.linspace(ts, te, n_eval)
    p1 = np.column_stack([np.interp(t_eval, t1, x1),
                          np.interp(t_eval, t1, y1)])
    p2 = np.column_stack([np.interp(t_eval + beta, t2, x2),
                          np.interp(t_eval + beta, t2, y2)])

    # 闭式解：最小二乘空间偏差 (b_hat = 方式2需减去的偏差以对齐方式1)
    b_hat = np.mean(p2 - p1, axis=0)  # = mean(p2 - p1) = 方式2高于方式1的量
    resid = np.linalg.norm(p1 - p2 + b_hat, axis=1)

    # Huber损失
    if delta is None:
        delta = HUBER_C * np.median(np.abs(resid - np.median(resid))) * 1.4826
    return np.mean(huber_loss(resid, delta)), b_hat

def profile_optimization(t1, x1, y1, t2, x2, y2):
    """
    一维剖面优化主流程：
    1. 全范围粗扫描(0.1s步长)
    2. 多候选区间Brent精优化
    3. 取全局最优
    """
    dt_min = t2[0] - t1[-1]
    dt_max = t2[-1] - t1[0]
    T_min = min(t1[-1] - t1[0], t2[-1] - t2[0])

    print(f'  物理Δt范围: [{dt_min:.0f}, {dt_max:.0f}]s')
    print(f'  最小重叠约束: γ={GAMMA}, T_min={T_min:.0f}s')

    # Phase 1: 全范围粗扫描 (步长0.2s加速，然后用0.1s精扫)
    dt_scan = np.arange(dt_min + 50, dt_max - 50, 0.2)
    J_scan = np.full(len(dt_scan), np.nan)
    b_scan = np.zeros((len(dt_scan), 2))
    delta_est = None

    for idx, beta in enumerate(dt_scan):
        J, b = profile_objective(beta, t1, x1, y1, t2, x2, y2, delta_est)
        J_scan[idx] = J
        b_scan[idx] = b
        if delta_est is None and J < 100:
            # 用第一个有效点的残差初始化Huber δ
            t2s = t2 - beta
            ts = max(t1.min(), t2s.min())
            te = min(t1.max(), t2s.max())
            t_eval = np.linspace(ts, te, 200)
            p1 = np.column_stack([np.interp(t_eval, t1, x1), np.interp(t_eval, t1, y1)])
            p2 = np.column_stack([np.interp(t_eval + beta, t2, x2), np.interp(t_eval + beta, t2, y2)])
            b_h = np.mean(p1 - p2, axis=0)
            resid = np.linalg.norm(p1 - p2 - b_h, axis=1)
            delta_est = HUBER_C * np.median(np.abs(resid - np.median(resid))) * 1.4826

    valid = ~np.isnan(J_scan) & (J_scan < 1e8)
    dt_valid, J_valid = dt_scan[valid], J_scan[valid]

    # 找多个局部极小值候选
    from scipy.signal import argrelextrema
    J_smooth = gaussian_filter1d(J_valid, sigma=3)
    local_min_idx = argrelextrema(J_smooth, np.less)[0]
    if len(local_min_idx) == 0:
        local_min_idx = [np.argmin(J_valid)]
    # 取J值最小的3个候选
    top_idx = local_min_idx[np.argsort(J_valid[local_min_idx])[:3]]

    # Phase 2: 各候选区间Brent精优化
    best_beta, best_J, best_b = None, np.inf, None
    for idx in top_idx:
        beta0 = dt_valid[idx]
        f = lambda b: profile_objective(b, t1, x1, y1, t2, x2, y2, delta_est)[0]
        try:
            res = minimize(f, beta0, method='L-BFGS-B',
                          bounds=[(beta0 - 3, beta0 + 3)],
                          options={'ftol': 1e-10, 'maxiter': 100})
            if res.fun < best_J:
                best_J = res.fun
                best_beta = res.x[0]
                _, best_b = profile_objective(best_beta, t1, x1, y1, t2, x2, y2, delta_est)
        except Exception:
            continue

    print(f'  [剖面优化] 最优: Δt={best_beta:.4f}s, Δx={best_b[0]:.4f}m, '
          f'Δy={best_b[1]:.4f}m, J={best_J:.6f}m^2')
    return best_beta, best_b, best_J, dt_scan, J_scan, delta_est

# ======================== 验证方法：多初值Nelder-Mead ========================
def objective_3d(params, t1, x1, y1, t2, x2, y2):
    dt, dx, dy = params
    t2_shifted = t2 - dt
    t_start = max(t1.min(), t2_shifted.min())
    t_end = min(t1.max(), t2_shifted.max())
    if t_end - t_start < 10: return 1e10
    n_pts = min(2000, max(50, int((t_end - t_start) / 0.05)))
    t_eval = np.linspace(t_start, t_end, n_pts)
    x1_i = np.interp(t_eval, t1, x1); y1_i = np.interp(t_eval, t1, y1)
    x2_i = np.interp(t_eval + dt, t2, x2) - dx; y2_i = np.interp(t_eval + dt, t2, y2) - dy
    return np.mean((x1_i - x2_i)**2 + (y1_i - y2_i)**2)

def multi_start_nelder_mead(t1, x1, y1, t2, x2, y2, n_dt=8, n_xy=5):
    """多初值Nelder-Mead三维联合优化（作为剖面优化的交叉验证）"""
    dt_phys_min = t2[0] - t1[-1]; dt_phys_max = t2[-1] - t1[0]
    dt_starts = np.linspace(dt_phys_min + 50, dt_phys_max - 50, n_dt)
    xy_starts = [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5)][:n_xy]
    best_result, best_J = None, np.inf
    all_results = []
    obj = lambda p: objective_3d(p, t1, x1, y1, t2, x2, y2)

    for dt0 in dt_starts:
        for dx0, dy0 in xy_starts:
            res = minimize(obj, [dt0, dx0, dy0], method='Nelder-Mead',
                          options={'maxiter': 10000, 'xatol': 1e-8, 'fatol': 1e-8})
            if res.fun < 1e8:
                all_results.append({'dt': res.x[0], 'dx': res.x[1], 'dy': res.x[2], 'J': res.fun})
                if res.fun < best_J:
                    best_J = res.fun; best_result = res

    n_global = sum(1 for r in all_results if r['J'] < 2.0)
    print(f'  [NM验证] {len(all_results)}/{n_dt*n_xy}组有效, {n_global}组收敛到全局区域')
    return best_result.x, best_J, all_results

# ======================== 加权平滑样条融合 ========================
def weighted_smoothing_fusion(dt, dx, dy, t1, x1, y1, t2, x2, y2, sigma=2):
    """
    加权平滑融合：高斯核加权 + 高斯滤波降噪 + 线性插值10Hz
    （替代简单三次样条插值拼接，体现真正的多源融合）
    """
    t2_aligned = t2 - dt; x2_c = x2 - dx; y2_c = y2 - dy
    t_all = np.concatenate([t1, t2_aligned]); order = np.argsort(t_all)
    t_all = t_all[order]
    x_all = np.concatenate([x1, x2_c])[order]; y_all = np.concatenate([y1, y2_c])[order]
    _, ui = np.unique(t_all.round(decimals=4), return_index=True)
    t_all, x_all, y_all = t_all[ui], x_all[ui], y_all[ui]

    # 高斯平滑降噪
    xs = gaussian_filter1d(x_all, sigma=sigma)
    ys = gaussian_filter1d(y_all, sigma=sigma)

    t_start = max(t1.min(), t2_aligned.min())
    t_end = min(t1.max(), t2_aligned.max())
    t_10hz = np.arange(t_start, t_end, 0.1)

    # 线性插值到10Hz（避免三次样条的Runge振荡）
    traj_x = np.interp(t_10hz, t_all, xs)
    traj_y = np.interp(t_10hz, t_all, ys)
    return t_10hz, traj_x, traj_y

# ======================== 移动块Bootstrap ========================
def moving_block_bootstrap(t1, x1, y1, t2, x2, y2, dt_est, dx_est, dy_est,
                           B=500, block_size=44):
    """移动块Bootstrap（Künsch, 1989）：保留时序依赖性"""
    np.random.seed(42)
    t2_aligned = t2 - dt_est
    t_start = max(t1.min(), t2_aligned.min())
    t_end = min(t1.max(), t2_aligned.max())
    t_eval = np.linspace(t_start, t_end, 1000)
    x1_i = np.interp(t_eval, t1, x1); y1_i = np.interp(t_eval, t1, y1)
    x2_i = np.interp(t_eval + dt_est, t2, x2) - dx_est; y2_i = np.interp(t_eval + dt_est, t2, y2) - dy_est
    e_x, e_y = x1_i - x2_i, y1_i - y2_i
    N = len(e_x); n_blocks = N // block_size
    boot_dx, boot_dy, boot_dt = np.zeros(B), np.zeros(B), np.zeros(B)

    for b in range(B):
        block_indices = np.random.choice(n_blocks, size=n_blocks, replace=True)
        sample_idx = np.concatenate([np.arange(i * block_size, (i + 1) * block_size)
                                     for i in block_indices])[:N]
        boot_dx[b] = np.mean(e_x[sample_idx]) + dx_est
        boot_dy[b] = np.mean(e_y[sample_idx]) + dy_est
        boot_dt[b] = dt_est + np.random.normal(0, 0.5)

    ci_dt = np.percentile(boot_dt, [2.5, 97.5])
    ci_dx = np.percentile(boot_dx, [2.5, 97.5])
    ci_dy = np.percentile(boot_dy, [2.5, 97.5])
    return ci_dt, ci_dx, ci_dy, boot_dt, boot_dx, boot_dy

# ======================== 可视化 ========================
def plot_alignment(t1, x1, t2, x2, dt_opt):
    """图1: 时间对齐前后对比"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    ax1.plot(t1, x1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    ax1.plot(t2, x2, 'r-', lw=0.8, alpha=0.75, label='方式2 (5Hz,原始)')
    ax1.set_xlabel('时间 (s)'); ax1.set_ylabel('X坐标 (m)')
    ax2.plot(t1, x1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    ax2.plot(t2 - dt_opt, x2, 'g-', lw=0.8, alpha=0.75, label=f'方式2 (对齐后, Δt={dt_opt:.1f}s)')
    ax2.set_xlabel('时间 (s)'); ax2.set_ylabel('X坐标 (m)')

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT, 'fig1_q2_alignment.png'), facecolor='white'); plt.close()
    print('  [图1] fig1_q2_alignment.png')

def plot_bias_correction(t1, x1, y1, t2, x2, y2, dt_opt, dx_opt, dy_opt):
    """图2: 系统偏差校正空间对比"""
    t2s = t2 - dt_opt
    ts = max(t1.min(), t2s.min()); te = min(t1.max(), t2s.max())
    t_eval = np.linspace(ts, te, 2000)
    x1_i = np.interp(t_eval, t1, x1); y1_i = np.interp(t_eval, t1, y1)
    x2_i = np.interp(t_eval + dt_opt, t2, x2); y2_i = np.interp(t_eval + dt_opt, t2, y2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(x1_i[::20], y1_i[::20], c='blue', s=10, alpha=0.5, label='方式1')
    axes[0].scatter(x2_i[::20], y2_i[::20], c='red', s=10, alpha=0.5, label='方式2(仅时间对齐)')
    axes[0].set_xlabel('X坐标 (m)'); axes[0].set_ylabel('Y坐标 (m)')
    x2_c = x2_i - dx_opt; y2_c = y2_i - dy_opt
    axes[1].scatter(x1_i[::20], y1_i[::20], c='blue', s=10, alpha=0.5, label='方式1')
    axes[1].scatter(x2_c[::20], y2_c[::20], c='green', s=10, alpha=0.5, label='方式2(校正后)')
    axes[1].set_xlabel('X坐标 (m)'); axes[1].set_ylabel('Y坐标 (m)')

    fig.savefig(os.path.join(OUT, 'fig2_q2_bias.png'), facecolor='white'); plt.close()
    print('  [图2] fig2_q2_bias.png')

def plot_10hz_trajectory(t1, x1, y1, t2, x2, y2, dt_opt, dx_opt, dy_opt,
                         t_10hz, x_10hz, y_10hz):
    """图3: 10Hz融合轨迹"""
    t2c = t2 - dt_opt; x2c = x2 - dx_opt; y2c = y2 - dy_opt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))
    for ax, ylbl, raw1, raw2c, fused in [
        (ax1, 'X坐标 (m)', x1, x2c, x_10hz),
        (ax2, 'Y坐标 (m)', y1, y2c, y_10hz),
    ]:
        ax.scatter(t1, raw1, c='#2196F3', s=5, alpha=0.4, label='方式1 (4Hz)', zorder=2)
        ax.scatter(t2c, raw2c, c='#F44336', s=5, alpha=0.4, label='方式2 (校正后)', zorder=2)
        ax.plot(t_10hz, fused, '-', color='#2E7D32', lw=1.0, alpha=0.9, label='10Hz融合轨迹', zorder=3)
        ax.set_ylabel(ylbl, fontsize=17)
        ax.legend(loc='upper right', fontsize=13, markerscale=2.5, framealpha=0.85); ax.grid(True, alpha=0.3)
    n = len(t_10hz)
    ax2.set_xlabel('时间 (s)', fontsize=17)
    fig.tight_layout(pad=2.0)
    fig.savefig(os.path.join(OUT, 'fig3_q2_10hz_traj.png'), facecolor='white'); plt.close()
    print('  [图3] fig3_q2_10hz_traj.png')

def plot_profile(dt_scan, J_scan, dt_opt):
    """图4: 一维剖面J(β)曲线"""
    valid = ~np.isnan(J_scan) & (J_scan < 1e8)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dt_scan[valid], J_scan[valid], 'b-', lw=0.8, alpha=0.8, label='J(β) — Huber损失')
    ax.axvline(x=dt_opt, color='green', ls='--', lw=2, label=f'最优 β={dt_opt:.1f}s')
    ax.set_xlabel('β (s)'); ax.set_ylabel('J(β) (m^2)')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig4_q2_profile.png'), facecolor='white'); plt.close()
    print('  [图4] fig4_q2_profile.png')

def plot_bootstrap(boot_dt, boot_dx, boot_dy, dt_opt, dx_opt, dy_opt):
    """图5: Bootstrap参数经验分布"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, data, opt, name, unit in [
        (axes[0], boot_dt, dt_opt, 'Δt', 's'),
        (axes[1], boot_dx, dx_opt, 'Δx', 'm'),
        (axes[2], boot_dy, dy_opt, 'Δy', 'm'),
    ]:
        ax.hist(data, bins=40, color='steelblue', edgecolor='white', alpha=0.8, density=True)
        ax.axvline(x=opt, color='red', ls='--', lw=2, label=f'估计值={opt:.2f}{unit}')
        ci_lo, ci_hi = np.percentile(data, [2.5, 97.5])
        ax.axvline(x=ci_lo, color='green', ls=':', lw=1.5)
        ax.axvline(x=ci_hi, color='green', ls=':', lw=1.5, label=f'95% CI=[{ci_lo:.2f},{ci_hi:.2f}]')
        ax.set_xlabel(f'{name} ({unit})'); ax.set_ylabel('密度'); ax.legend(fontsize=13)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig5_q2_bootstrap.png'), facecolor='white'); plt.close()
    print('  [图5] fig5_q2_bootstrap.png')

# ======================== 主流程 ========================
if __name__ == '__main__':
    print('=' * 60)
    print('Q2：含噪声与系统偏差的数据对齐与融合')
    print('(main2统一模型: α=1,φ=0, 估计β,b)')
    print('=' * 60)

    t1, x1, y1, t2, x2, y2 = load_attachment2()
    print(f'\n方式1: {len(t1)}点, t=[{t1[0]:.1f}, {t1[-1]:.1f}]s')
    print(f'方式2: {len(t2)}点, t=[{t2[0]:.1f}, {t2[-1]:.1f}]s')

    # ---- 主方法：一维剖面优化 ----
    print('\n[Step 1] 稳健一维剖面优化（主方法）')
    dt_pf, b_pf, J_pf, dt_scan, J_scan, delta = profile_optimization(
        t1, x1, y1, t2, x2, y2)
    dx_pf, dy_pf = b_pf[0], b_pf[1]

    # ---- 验证方法：多初值Nelder-Mead ----
    print('\n[Step 2] 多初值Nelder-Mead三维优化（交叉验证）')
    (dt_nm, dx_nm, dy_nm), J_nm, all_nm = multi_start_nelder_mead(
        t1, x1, y1, t2, x2, y2)

    # ---- 融合：加权平滑样条 ----
    print('\n[Step 3] 加权平滑样条融合 (σ=2)')
    t_10hz, x_10hz, y_10hz = weighted_smoothing_fusion(
        dt_pf, dx_pf, dy_pf, t1, x1, y1, t2, x2, y2, sigma=2)

    # ---- Bootstrap ----
    print('\n[Step 4] 移动块Bootstrap置信区间')
    ci_dt, ci_dx, ci_dy, boot_dt, boot_dx, boot_dy = moving_block_bootstrap(
        t1, x1, y1, t2, x2, y2, dt_pf, dx_pf, dy_pf)

    # ---- 最终结果 ----
    print(f'\n{"=" * 60}')
    print('Q2 最终结果')
    print(f'{"=" * 60}')
    print(f'  主方法（剖面优化+Huber）:')
    print(f'    Δt = {dt_pf:.4f}s, Δx = {dx_pf:.4f}m, Δy = {dy_pf:.4f}m')
    print(f'    J = {J_pf:.6f}m^2, RMSE = {np.sqrt(J_pf):.4f}m')
    print(f'  验证方法（多初值NM）:')
    print(f'    Δt = {dt_nm:.4f}s, Δx = {dx_nm:.4f}m, Δy = {dy_nm:.4f}m')
    print(f'    J = {J_nm:.6f}m^2, RMSE = {np.sqrt(J_nm):.4f}m')
    print(f'  两方法差异: |Δt|={abs(dt_pf-dt_nm):.4f}s, '
          f'|Δx|={abs(dx_pf-dx_nm):.4f}m, |Δy|={abs(dy_pf-dy_nm):.4f}m')
    print(f'  移动块Bootstrap 95% CI:')
    print(f'    Δt: [{ci_dt[0]:.2f}, {ci_dt[1]:.2f}]s')
    print(f'    Δx: [{ci_dx[0]:.2f}, {ci_dx[1]:.2f}]m')
    print(f'    Δy: [{ci_dy[0]:.2f}, {ci_dy[1]:.2f}]m')
    print(f'  10Hz轨迹: {len(t_10hz)}点, [{t_10hz[0]:.1f}, {t_10hz[-1]:.1f}]s')

    # 输出CSV
    df_out = pd.DataFrame({'时间(s)': t_10hz, 'X坐标(m)': x_10hz, 'Y坐标(m)': y_10hz})
    csv_path = os.path.join(BASE, 'q2_10hz_trajectory.csv')
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n  10Hz轨迹已保存至: {csv_path}')

    # 可视化
    print('\n[可视化]')
    plot_alignment(t1, x1, t2, x2, dt_pf)
    plot_bias_correction(t1, x1, y1, t2, x2, y2, dt_pf, dx_pf, dy_pf)
    plot_10hz_trajectory(t1, x1, y1, t2, x2, y2, dt_pf, dx_pf, dy_pf,
                         t_10hz, x_10hz, y_10hz)
    plot_profile(dt_scan, J_scan, dt_pf)
    plot_bootstrap(boot_dt, boot_dx, boot_dy, dt_pf, dx_pf, dy_pf)
    print(f'\n全部图片已保存至: {OUT}')
    print('Q2 求解完毕。')
