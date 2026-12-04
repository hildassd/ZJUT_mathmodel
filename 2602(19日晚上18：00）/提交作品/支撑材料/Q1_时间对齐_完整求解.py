import numpy as np
import pandas as pd
from scipy import interpolate, optimize, signal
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

GAMMA = 0.6  # 最小重叠比例约束

# ======================== 数据加载 ========================
def load_attachment1():
    df1 = pd.read_excel(os.path.join(DATA, '附件1.xlsx'), sheet_name='方式1(4Hz)')
    df2 = pd.read_excel(os.path.join(DATA, '附件1.xlsx'), sheet_name='方式2(5Hz)')
    t1 = df1['时间(s)'].values; x1 = df1['X坐标(m)'].values; y1 = df1['Y坐标(m)'].values
    t2 = df2['时间(s)'].values; x2 = df2['X坐标(m)'].values; y2 = df2['Y坐标(m)'].values
    return t1, x1, y1, t2, x2, y2

# ======================== 核心算法 ========================
def compute_velocity(t, x, y):
    dt_actual = np.diff(t)
    vx = np.diff(x) / dt_actual; vy = np.diff(y) / dt_actual
    return np.sqrt(vx**2 + vy**2)

def coarse_cross_correlation(v1, v2, t1, t2, K=5000):
    """速度互相关粗估计（广义互相关[Knapp & Carter, 1976]）"""
    t_min = max(t1[:-1].min(), t2[:-1].min())
    t_max = min(t1[:-1].max(), t2[:-1].max())
    t_grid = np.linspace(t_min, t_max, K)
    v1_i = np.interp(t_grid, t1[:-1], v1); v2_i = np.interp(t_grid, t2[:-1], v2)
    v1_dm = v1_i - v1_i.mean(); v2_dm = v2_i - v2_i.mean()
    corr = signal.correlate(v1_dm, v2_dm, mode='same')
    lags = signal.correlation_lags(len(v1_dm), len(v2_dm), mode='same')
    m_star = np.argmax(np.abs(corr))
    dt_grid = t_grid[1] - t_grid[0]
    dt_coarse = lags[m_star] * dt_grid
    print(f'  [粗估计] 互相关峰值时延: {dt_coarse:.4f}s (网格分辨率: {dt_grid:.4f}s)')
    return dt_coarse

def objective_J(dt, t1, x1, y1, t2, x2, y2, gamma=GAMMA):
    """目标函数 J(Δt) = 重叠区间位置残差均方值（带最小重叠约束）"""
    t2_shifted = t2 - dt
    t_start = max(t1.min(), t2_shifted.min())
    t_end = min(t1.max(), t2_shifted.max())
    T_overlap = t_end - t_start
    T_min = min(t1[-1] - t1[0], t2[-1] - t2[0])
    if T_overlap < gamma * T_min:
        return np.nan  # 不满足最小重叠约束
    n_pts = min(2000, max(10, int(T_overlap / 0.05)))
    t_eval = np.linspace(t_start, t_end, n_pts)
    x1_i = np.interp(t_eval, t1, x1); y1_i = np.interp(t_eval, t1, y1)
    x2_i = np.interp(t_eval + dt, t2, x2); y2_i = np.interp(t_eval + dt, t2, y2)
    return np.mean((x1_i - x2_i)**2 + (y1_i - y2_i)**2)

def wide_range_scan_and_brent(t1, x1, y1, t2, x2, y2,
                              search_range=(-300, 300), grid_step=0.1):
    """全局扫描(0.1s步长) + Brent精优化（Brent, 1973）"""
    print(f'  [扫描] 搜索区间: {search_range}, 步长: {grid_step}s')
    dt_scan = np.arange(search_range[0], search_range[1], grid_step)
    J_scan = np.array([objective_J(d, t1, x1, y1, t2, x2, y2) for d in dt_scan])
    valid = ~np.isnan(J_scan)
    dt_valid, J_valid = dt_scan[valid], J_scan[valid]
    idx_min = np.argmin(J_valid)
    dt_coarse, J_coarse = dt_valid[idx_min], J_valid[idx_min]
    print(f'  [扫描] 全局最优区域: dt≈{dt_coarse:.2f}s, J≈{J_coarse:.8f}m^2')

    margin = 5.0
    f = lambda d: objective_J(d, t1, x1, y1, t2, x2, y2)
    result = optimize.minimize_scalar(
        f, bounds=(dt_coarse - margin, dt_coarse + margin), method='bounded')
    print(f'  [Brent] 精优化: dt={result.x:.6f}s, J={result.fun:.12f}m^2')
    return result.x, result.fun, dt_scan, J_scan

def compute_direct_residual(dt_opt, t1, x1, y1, t2, x2, y2, n_eval=2000):
    """直接计算重叠区间逐点残差及RMSE"""
    t2_aligned = t2 - dt_opt
    t_start = max(t1.min(), t2_aligned.min())
    t_end = min(t1.max(), t2_aligned.max())
    t_eval = np.linspace(t_start, t_end, n_eval)
    x1_i = np.interp(t_eval, t1, x1); y1_i = np.interp(t_eval, t1, y1)
    x2_i = np.interp(t_eval + dt_opt, t2, x2); y2_i = np.interp(t_eval + dt_opt, t2, y2)
    dx, dy = x1_i - x2_i, y1_i - y2_i
    rmse = np.sqrt(np.mean(dx**2 + dy**2))
    return rmse, dx, dy, t_eval

def generate_10hz_trajectory(dt_opt, t1, x1, y1, t2, x2, y2):
    """三次样条插值生成10Hz轨迹（无噪声下三次样条精度高）"""
    t2_aligned = t2 - dt_opt
    t_all = np.concatenate([t1, t2_aligned]); order = np.argsort(t_all)
    t_all = t_all[order]
    x_all = np.concatenate([x1, x2])[order]; y_all = np.concatenate([y1, y2])[order]
    _, ui = np.unique(t_all.round(decimals=4), return_index=True)
    t_all, x_all, y_all = t_all[ui], x_all[ui], y_all[ui]
    t_start = max(t1.min(), t2_aligned.min())
    t_end = min(t1.max(), t2_aligned.max())
    t_10hz = np.arange(t_start, t_end, 0.1)
    fx = interpolate.interp1d(t_all, x_all, kind='cubic',
                              bounds_error=False, fill_value='extrapolate')
    fy = interpolate.interp1d(t_all, y_all, kind='cubic',
                              bounds_error=False, fill_value='extrapolate')
    return t_10hz, fx(t_10hz), fy(t_10hz)

# ======================== 可视化 ========================
def plot_alignment(t1, x1, y1, t2, x2, y2, dt_opt):
    """图1: 时间对齐前后XY坐标对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    t2p = t2 - dt_opt

    # 对齐前 X
    axes[0, 0].plot(t1, x1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    axes[0, 0].plot(t2, x2, 'r-', lw=0.8, alpha=0.75, label='方式2 (5Hz,原始)')
    axes[0, 0].legend(fontsize=13); axes[0, 0].grid(True, alpha=0.3)
    # 对齐后 X
    axes[0, 1].plot(t1, x1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    axes[0, 1].plot(t2p, x2, 'g-', lw=0.8, alpha=0.75, label=f'方式2 (Δt={dt_opt:.1f}s)')
    axes[0, 1].legend(fontsize=13); axes[0, 1].grid(True, alpha=0.3)
    # 对齐前 Y
    axes[1, 0].plot(t1, y1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    axes[1, 0].plot(t2, y2, 'r-', lw=0.8, alpha=0.75, label='方式2 (5Hz,原始)')
    axes[1, 0].set_xlabel('时间 (s)'); axes[1, 0].set_ylabel('Y坐标 (m)')
    axes[1, 0].legend(fontsize=13); axes[1, 0].grid(True, alpha=0.3)
    # 对齐后 Y
    axes[1, 1].plot(t1, y1, 'b-', lw=0.8, alpha=0.75, label='方式1 (4Hz)')
    axes[1, 1].plot(t2p, y2, 'g-', lw=0.8, alpha=0.75, label=f'方式2 (Δt={dt_opt:.1f}s)')
    axes[1, 1].set_xlabel('时间 (s)'); axes[1, 1].set_ylabel('Y坐标 (m)')
    axes[1, 1].legend(fontsize=13); axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT, 'fig1_q1_alignment.png'), facecolor='white')
    plt.close()
    print('  [图1] fig1_q1_alignment.png')

def plot_10hz_trajectory(t1, x1, y1, t2, x2, y2, dt_opt,
                         t_10hz, x_10hz, y_10hz):
    """图2: 10Hz融合位置轨迹"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))
    t2p = t2 - dt_opt
    n = len(t_10hz)

    for ax, ylbl, raw1, raw2, fused in [
        (ax1, 'X坐标 (m)', x1, x2, x_10hz),
        (ax2, 'Y坐标 (m)', y1, y2, y_10hz),
    ]:
        ax.scatter(t1, raw1, c='#2196F3', s=5, alpha=0.4, label='方式1 (4Hz)', zorder=2)
        ax.scatter(t2p, raw2, c='#F44336', s=5, alpha=0.4, label='方式2 (5Hz,对齐后)', zorder=2)
        ax.plot(t_10hz, fused, '-', color='#2E7D32', lw=1.0, alpha=0.9,
                label='10Hz融合轨迹', zorder=3)
        ax.set_ylabel(ylbl, fontsize=17)
        ax.legend(loc='upper right', fontsize=13, markerscale=2.5, framealpha=0.85)
        ax.grid(True, alpha=0.3)

    ax2.set_xlabel('时间 (s)', fontsize=17)
    fig.tight_layout(pad=2.0)
    fig.savefig(os.path.join(OUT, 'fig2_q1_10hz_traj.png'), facecolor='white')
    plt.close()
    print('  [图2] fig2_q1_10hz_traj.png')

def plot_search_comparison(dt_scan, J_scan, dt_opt):
    """图3: 搜索区间对比（窄区间[-10,10] vs 宽区间[-300,300]）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

    # 窄区间
    dt_narrow = np.linspace(-10, 10, 1000)
    J_narrow = np.array([J_scan[np.argmin(np.abs(dt_scan - d))]
                         if np.min(np.abs(dt_scan - d)) < 0.05 else np.nan
                         for d in dt_narrow])
    ax1.plot(dt_narrow, J_narrow, 'b-', lw=1)
    ax1.axvline(x=-10, color='red', ls='--', alpha=0.5, label='边界解 Δt=-10s')
    ax1.set_xlabel('Δt (s)'); ax1.set_ylabel('J(Δt) (m^2)')

    # 宽区间
    valid = ~np.isnan(J_scan)
    ax2.plot(dt_scan[valid], J_scan[valid], 'b-', lw=1)
    ax2.axvline(x=dt_opt, color='green', ls='--', alpha=0.5,
                label=f'全局最优 Δt={dt_opt:.1f}s')
    ax2.set_xlabel('Δt (s)'); ax2.set_ylabel('J(Δt) (m^2)')

    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(OUT, 'fig3_q1_search.png'), facecolor='white')
    plt.close()
    print('  [图3] fig3_q1_search.png')

def plot_sensitivity(t1, x1, y1, t2, x2, y2, dt_opt):
    """图4: Δt最优值附近扰动灵敏度"""
    offsets = np.array([-1.0, -0.5, -0.2, -0.1, -0.05, -0.01,
                        0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
    rmses = []
    for off in offsets:
        rmse, _, _, _ = compute_direct_residual(dt_opt + off, t1, x1, y1, t2, x2, y2)
        rmses.append(rmse)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(offsets, rmses, 'bo-', markersize=8, lw=2)
    ax.axvline(x=0, color='green', ls='--', alpha=0.5, label=f'最优 Δt={dt_opt:.3f}s')
    ax.set_xlabel('Δt 偏移 (s)'); ax.set_ylabel('RMSE (m)')
    ax.legend(); ax.grid(True, alpha=0.3)

    for off, rmse in zip(offsets, rmses):
        if abs(off) <= 0.1:
            ax.annotate(f'{rmse:.1e}', (off, rmse), textcoords="offset points",
                        xytext=(0, 10), ha='center', fontsize=12)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig4_q1_sensitivity.png'), facecolor='white')
    plt.close()
    print('  [图4] fig4_q1_sensitivity.png')

    # 打印灵敏度表
    print('\n  Δt灵敏度表:')
    print(f'  {"Δt偏移(s)":>10}  {"RMSE(m)":>12}')
    for off, rmse in zip(offsets, rmses):
        print(f'  {off:+10.3f}  {rmse:>12.6f}')

# ======================== 主流程 ========================
if __name__ == '__main__':
    print('=' * 60)
    print('Q1：无噪声条件下的时间对齐模型 (main2统一模型: α=1,φ=0,b=0)')
    print('=' * 60)

    t1, x1, y1, t2, x2, y2 = load_attachment1()
    print(f'\n方式1: {len(t1)}点, t=[{t1[0]:.1f}, {t1[-1]:.1f}]s')
    print(f'方式2: {len(t2)}点, t=[{t2[0]:.1f}, {t2[-1]:.1f}]s')
    dt_phys = (t2[0] - t1[-1], t2[-1] - t1[0])
    print(f'物理Δt范围: [{dt_phys[0]:.1f}, {dt_phys[1]:.1f}]s')
    print(f'最小重叠比例约束: γ={GAMMA}')

    # Step 1: 速度互相关粗估计
    print('\n[Step 1] 速度互相关粗估计')
    v1 = compute_velocity(t1, x1, y1); v2 = compute_velocity(t2, x2, y2)
    dt_coarse = coarse_cross_correlation(v1, v2, t1, t2)

    # Step 2: 全局扫描 + Brent精优化
    print('\n[Step 2] 全局扫描 + Brent精优化')
    dt_opt, J_min, dt_scan, J_scan = wide_range_scan_and_brent(
        t1, x1, y1, t2, x2, y2, search_range=(-300, 300), grid_step=0.1)

    # Step 3: 直接残差验证
    print('\n[Step 3] 直接残差验证（不经融合轨迹，避免循环论证）')
    rmse, dx, dy, t_eval = compute_direct_residual(dt_opt, t1, x1, y1, t2, x2, y2)

    # Step 4: 10Hz融合轨迹
    print('\n[Step 4] 生成10Hz融合轨迹')
    t_10hz, x_10hz, y_10hz = generate_10hz_trajectory(
        dt_opt, t1, x1, y1, t2, x2, y2)

    # ── 最终结果 ──
    print(f'\n{"=" * 60}')
    print('Q1 最终结果')
    print(f'{"=" * 60}')
    print(f'  Δt     = {dt_opt:.4f} s （方式2晚于方式1 {abs(dt_opt):.1f}s开机）')
    print(f'  J(Δt)  = {J_min:.6e} m^2')
    print(f'  RMSE   = {rmse:.8f} m')
    print(f'  最大残差 = max(|dx|,|dy|) = ({np.max(np.abs(dx)):.2e}, {np.max(np.abs(dy)):.2e}) m')
    print(f'  10Hz轨迹: {len(t_10hz)}点, [{t_10hz[0]:.1f}, {t_10hz[-1]:.1f}]s')
    print(f'  说明: J≈0，与无噪声条件一致；问题1作为后续模型的正确性基准')

    # 输出CSV
    df_out = pd.DataFrame({'时间(s)': t_10hz, 'X坐标(m)': x_10hz, 'Y坐标(m)': y_10hz})
    csv_path = os.path.join(BASE, 'q1_10hz_trajectory.csv')
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n  10Hz轨迹已保存至: {csv_path}')

    # 可视化
    print('\n[可视化]')
    plot_alignment(t1, x1, y1, t2, x2, y2, dt_opt)
    plot_10hz_trajectory(t1, x1, y1, t2, x2, y2, dt_opt, t_10hz, x_10hz, y_10hz)
    plot_search_comparison(dt_scan, J_scan, dt_opt)
    plot_sensitivity(t1, x1, y1, t2, x2, y2, dt_opt)
    print(f'\n全部图片已保存至: {OUT}')
    print('Q1 求解完毕。')
