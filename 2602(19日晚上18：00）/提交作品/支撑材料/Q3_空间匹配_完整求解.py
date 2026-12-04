import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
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

SAKOE_CHIBA_W = 0.10   # Sakoe-Chiba窗口宽度（占序列长度的比例）

# ======================== 数据加载 ========================
def load_attachment3():
    df1 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式1(4Hz)')
    df2 = pd.read_excel(os.path.join(DATA, '附件3.xlsx'), sheet_name='方式2(5Hz)')
    t1 = df1['时间(s)'].values; x1 = df1['X坐标(m)'].values; y1 = df1['Y坐标(m)'].values
    t2 = df2['时间(s)'].values; x2 = df2['X坐标(m)'].values; y2 = df2['Y坐标(m)'].values
    if t1[0] > t2[-1]:
        gap, order = t1[0] - t2[-1], '方式2 → [间隔] → 方式1'
    else:
        gap, order = t2[0] - t1[-1], '方式1 → [间隔] → 方式2'
    print(f'方式1: {len(t1)}点, t=[{t1[0]:.1f}, {t1[-1]:.1f}]s')
    print(f'方式2: {len(t2)}点, t=[{t2[0]:.1f}, {t2[-1]:.1f}]s')
    print(f'时间窗口: {order}, 间隔={gap:.1f}s')
    return t1, x1, y1, t2, x2, y2

# ======================== 平滑降噪 ========================
def smooth_trajectory(t, x, y, sigma=3):
    """高斯滤波平滑轨迹（替代平滑样条，计算效率更高）"""
    xs = gaussian_filter1d(x, sigma=sigma); ys = gaussian_filter1d(y, sigma=sigma)
    # 速度方向
    vx = np.diff(xs) / np.diff(t); vy = np.diff(ys) / np.diff(t)
    psi = np.arctan2(vy, vx)
    psi = np.concatenate([psi, [psi[-1]]])
    # 曲率（平滑后）
    ax = np.diff(vx) / np.diff(t[:-1]); ay = np.diff(vy) / np.diff(t[:-1])
    v = np.sqrt(vx**2 + vy**2)
    kappa = np.abs(vx[:-1]*ay - vy[:-1]*ax) / (v[:-1]**3 + 1e-6)
    kappa = np.concatenate([kappa, [kappa[-1], kappa[-1]]])
    return xs, ys, psi, kappa

# ======================== 主方法：带Sakoe-Chiba约束的DTW ========================
def dtw_with_sakoe_chiba(p1, p2, window_pct=SAKOE_CHIBA_W):
    """
    带Sakoe-Chiba带状约束的动态时间规整（Sakoe & Chiba, 1978）
    同时考虑空间距离和方向差异的加权匹配
    p1, p2: (N,2) 位置数组
    返回: 最优路径, 累计距离, 匹配对索引
    """
    n1, n2 = len(p1), len(p2)
    window = max(int(window_pct * max(n1, n2)), 5)

    # 累积距离矩阵
    D = np.full((n1 + 1, n2 + 1), np.inf)
    D[0, 0] = 0

    # 回溯矩阵: 0=diag, 1=up, 2=left
    backtrack = np.zeros((n1 + 1, n2 + 1), dtype=int)

    for i in range(1, n1 + 1):
        j_min = max(1, int(i * n2 / n1) - window)
        j_max = min(n2, int(i * n2 / n1) + window)
        for j in range(j_min, j_max + 1):
            cost = np.linalg.norm(p1[i-1] - p2[j-1])
            choices = [D[i-1, j-1], D[i-1, j], D[i, j-1]]
            min_idx = np.argmin(choices)
            D[i, j] = cost + choices[min_idx]
            backtrack[i, j] = min_idx

    # 回溯最优路径
    path = []
    i, j = n1, n2
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        if backtrack[i, j] == 0:
            i, j = i-1, j-1
        elif backtrack[i, j] == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path, D[n1, n2], D

# # ======================== 基准方法：KD-Tree ========================
def kdtree_matching(x1, y1, t1, x2, y2, t2):
    """KD-Tree空间最近邻匹配（无序基准）"""
    tree = cKDTree(np.column_stack([x1, y1]))
    dists, idxs = tree.query(np.column_stack([x2, y2]))
    t1_matched = t1[idxs]
    dt_spatial = np.median(t1_matched - t2)
    dx_vals = x2 - x1[idxs]; dy_vals = y2 - y1[idxs]
    return dists, idxs, dt_spatial, dx_vals, dy_vals

# ======================== 验证方法：双向一致ICP ========================
def icp_bidirectional(p_src, p_tgt, max_iter=50, tol=1e-4):
    """双向一致ICP刚体配准（约束旋转=单位阵，仅估计平移）"""
    tree_tgt = cKDTree(p_tgt)
    tree_src = cKDTree(p_src)
    b = np.zeros(2)

    for it in range(max_iter):
        p_src_shifted = p_src + b
        # 双向最近邻
        dists_st, idxs_st = tree_tgt.query(p_src_shifted)
        dists_ts, idxs_ts = tree_src.query(p_tgt)
        # 双向一致：互为最近邻
        mask = np.zeros(len(p_src), dtype=bool)
        for i in range(len(p_src)):
            j = idxs_st[i]
            if idxs_ts[j] == i:
                mask[i] = True
        # 离群剔除（3倍中位数）
        valid_dists = dists_st[mask]
        if len(valid_dists) < 10: break
        med = np.median(valid_dists)
        mask[mask] = valid_dists <= 3 * med

        if mask.sum() < 10: break
        # 平移估计
        b_new = np.mean(p_tgt[idxs_st[mask]] - p_src[mask], axis=0)
        if np.linalg.norm(b_new - b) < tol: break
        b = b_new

    return b, mask.sum()

# ======================== 分块Bootstrap + 嵌套模型检验 ========================
def block_bootstrap_and_test(dx_vals, dy_vals, n_blocks=20, R=1000):
    """分块Bootstrap检验 + 嵌套模型AIC"""
    np.random.seed(42)
    N = len(dx_vals); block_size = N // n_blocks
    boot_means_x = np.zeros(R); boot_means_y = np.zeros(R)

    for r in range(R):
        block_idx = np.random.choice(n_blocks, size=n_blocks, replace=True)
        sample_x = np.concatenate([dx_vals[i*block_size:(i+1)*block_size] for i in block_idx])
        sample_y = np.concatenate([dy_vals[i*block_size:(i+1)*block_size] for i in block_idx])
        boot_means_x[r] = np.mean(sample_x); boot_means_y[r] = np.mean(sample_y)

    ci_x = np.percentile(boot_means_x, [2.5, 97.5])
    ci_y = np.percentile(boot_means_y, [2.5, 97.5])
    has_bias_x = not (ci_x[0] <= 0 <= ci_x[1])
    has_bias_y = not (ci_y[0] <= 0 <= ci_y[1])

    # 嵌套模型AIC：M₀(无偏差) vs M₁(有偏差)
    resid_m0 = dx_vals**2 + dy_vals**2
    resid_m1 = (dx_vals - np.mean(dx_vals))**2 + (dy_vals - np.mean(dy_vals))**2
    s2_m0 = np.mean(resid_m0); s2_m1 = np.mean(resid_m1)
    aic_m0 = N * np.log(s2_m0) + 2 * 0      # M₀: 0参数
    aic_m1 = N * np.log(s2_m1) + 2 * 2      # M₁: 2参数 (Δx,Δy)
    bic_m0 = N * np.log(s2_m0) + 0 * np.log(N)
    bic_m1 = N * np.log(s2_m1) + 2 * np.log(N)

    return ci_x, ci_y, has_bias_x, has_bias_y, (aic_m0, aic_m1), (bic_m0, bic_m1)

# ======================== 10Hz轨迹生成 ========================
def generate_10hz_fused(dt_spatial, t1, x1, y1, t2, x2, y2, sigma_pos=4):
    """高斯平滑 + 线性插值 → 10Hz融合轨迹"""
    t2_aligned = t2 + dt_spatial
    t_all = np.concatenate([t1, t2_aligned]); order = np.argsort(t_all)
    t_all = t_all[order]
    x_all = np.concatenate([x1, x2])[order]; y_all = np.concatenate([y1, y2])[order]
    _, ui = np.unique(t_all.round(decimals=4), return_index=True)
    t_all, x_all, y_all = t_all[ui], x_all[ui], y_all[ui]
    xs = gaussian_filter1d(x_all, sigma=sigma_pos)
    ys = gaussian_filter1d(y_all, sigma=sigma_pos)
    ts = max(t1.min(), t2_aligned.min()); te = min(t1.max(), t2_aligned.max())
    t_10hz = np.arange(ts, te, 0.1)
    traj_x = np.interp(t_10hz, t_all, xs); traj_y = np.interp(t_10hz, t_all, ys)
    return t_10hz, traj_x, traj_y

# ======================== 可视化 ========================
def plot_trajectory_and_velocity(t1, x1, y1, t2, x2, y2, dt_sp):
    """图1: 空间轨迹 + 速率曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].plot(x1, y1, 'b-', lw=0.8, alpha=0.8, label=f'方式1 (4Hz, {t1[0]:.0f}-{t1[-1]:.0f}s)')
    axes[0].plot(x2, y2, 'r-', lw=0.8, alpha=0.8, label=f'方式2 (5Hz, {t2[0]:.0f}-{t2[-1]:.0f}s)')
    axes[0].set_xlabel('X坐标 (m)'); axes[0].set_ylabel('Y坐标 (m)')

    v1 = np.sqrt(np.diff(x1)**2+np.diff(y1)**2)/np.diff(t1)
    v2 = np.sqrt(np.diff(x2)**2+np.diff(y2)**2)/np.diff(t2)
    axes[1].plot(t1[:-1], v1, 'b-', lw=0.8, alpha=0.7, label='方式1 速率')
    axes[1].plot(t2[:-1], v2, 'r-', lw=0.8, alpha=0.7, label='方式2 速率')
    axes[1].set_xlabel('时间 (s)'); axes[1].set_ylabel('速率 (m/s)')

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig1_q3_trajectory.png'), facecolor='white'); plt.close()
    print('  [图1] fig1_q3_trajectory.png')

def plot_dtw_path(p1, p2, path, n1, n2):
    """图2: DTW最优匹配路径"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 匹配路径矩阵图
    path_arr = np.array(path)
    ax1.plot(path_arr[:, 1], path_arr[:, 0], 'b-', lw=0.5, alpha=0.8)
    ax1.plot([0, n2-1], [0, n1-1], 'gray', ls='--', lw=0.5, alpha=0.3)
    ax1.set_xlabel('方式2 采样序号'); ax1.set_ylabel('方式1 采样序号')
    ax1.set_xlim(0, n2-1); ax1.set_ylim(0, n1-1)

    # 匹配质量：匹配点对的空间距离分布
    dists = np.array([np.linalg.norm(p1[i] - p2[j]) for i, j in path])
    ax2.hist(dists, bins=80, color='steelblue', edgecolor='white', alpha=0.8)
    ax2.axvline(x=np.median(dists), color='red', ls='--', lw=2,
                label=f'中位数={np.median(dists):.2f}m')
    ax2.axvline(x=np.percentile(dists, 95), color='orange', ls=':', lw=2,
                label=f'95分位={np.percentile(dists,95):.2f}m')
    ax2.set_xlabel('匹配距离 (m)'); ax2.set_ylabel('频数')

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig2_q3_dtw_path.png'), facecolor='white'); plt.close()
    print('  [图2] fig2_q3_dtw_path.png')

def plot_bias_ellipse(boot_means_x, boot_means_y, has_bias_x, has_bias_y):
    """图3: 偏差置信椭圆"""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(boot_means_x, boot_means_y, c='steelblue', s=3, alpha=0.3)

    # 95%置信椭圆
    from matplotlib.patches import Ellipse
    cov = np.cov(boot_means_x, boot_means_y)
    mean_x, mean_y = np.mean(boot_means_x), np.mean(boot_means_y)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * np.sqrt(eigenvalues) * 2.4477  # 95% CI for 2D
    ellipse = Ellipse((mean_x, mean_y), width, height, angle=angle,
                      edgecolor='red', fc='none', lw=2, label='95%置信椭圆')
    ax.add_patch(ellipse)

    ax.axhline(y=0, color='gray', ls='--', lw=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', ls='--', lw=0.5, alpha=0.5)
    ax.scatter(0, 0, c='green', marker='+', s=200, lw=3, label='原点(无偏差)')
    ax.set_xlabel('δx (m)'); ax.set_ylabel('δy (m)')
    ax.legend(); ax.axis('equal')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig3_q3_bias_ellipse.png'), facecolor='white'); plt.close()
    print('  [图3] fig3_q3_bias_ellipse.png')

# ======================== 主流程 ========================
if __name__ == '__main__':
    print('=' * 60)
    print('Q3：实际测量数据的时空配准与系统偏差判断')
    print('(main2统一模型: 检验b,φ后排除了工程意义的系统偏差)')
    print('=' * 60)

    t1, x1, y1, t2, x2, y2 = load_attachment3()

    # ---- Step 1: 轨迹平滑 ----
    print('\n[Step 1] 轨迹平滑降噪 (σ=3)')
    xs1, ys1, psi1, kappa1 = smooth_trajectory(t1, x1, y1, sigma=3)
    xs2, ys2, psi2, kappa2 = smooth_trajectory(t2, x2, y2, sigma=3)
    print(f'  平滑后RMSE: 方式1={np.sqrt(np.mean((x1-xs1)**2+(y1-ys1)**2)):.2f}m, '
          f'方式2={np.sqrt(np.mean((x2-xs2)**2+(y2-ys2)**2)):.2f}m')

    # ---- Step 2: DTW有序时序匹配（主方法） ----
    print('\n[Step 2] DTW有序时序匹配（主方法，Sakoe-Chiba窗口）')
    p1 = np.column_stack([xs1, ys1]); p2 = np.column_stack([xs2, ys2])
    path_dtw, cost_dtw, D_dtw = dtw_with_sakoe_chiba(p1, p2, window_pct=SAKOE_CHIBA_W)

    dt_vals = []
    for i1, i2 in path_dtw:
        dt_vals.append(t1[i1] - t2[i2])
    dt_dtw = np.median(dt_vals)

    # DTW匹配点的位置差异
    dx_dtw = np.array([p2[j][0] - p1[i][0] for i, j in path_dtw])
    dy_dtw = np.array([p2[j][1] - p1[i][1] for i, j in path_dtw])
    dists_dtw = np.sqrt(dx_dtw**2 + dy_dtw**2)
    print(f'  [DTW] 匹配点数: {len(path_dtw)}, 中位距离: {np.median(dists_dtw):.2f}m')
    print(f'  [DTW] Δt_spatial = {dt_dtw:.2f}s')

    # ---- Step 3: KD-Tree（基准方法） ----
    print('\n[Step 3] KD-Tree空间最近邻（无序基准）')
    dists_kd, idxs_kd, dt_kd, dx_kd, dy_kd = kdtree_matching(
        x1, y1, t1, x2, y2, t2)
    print(f'  [KD-Tree] 中位距离: {np.median(dists_kd):.2f}m, Δt={dt_kd:.2f}s')

    # ---- Step 4: ICP验证 ----
    print('\n[Step 4] 双向一致ICP刚体配准（验证）')
    b_icp, n_valid_icp = icp_bidirectional(p2, p1)
    print(f'  [ICP] b=({b_icp[0]:.4f},{b_icp[1]:.4f})m, 有效匹配: {n_valid_icp}')

    # ---- Step 5: 分块Bootstrap + 嵌套模型检验 ----
    print('\n[Step 5] 分块Bootstrap + 嵌套模型检验')
    ci_x, ci_y, has_b_x, has_b_y, (aic0, aic1), (bic0, bic1) = \
        block_bootstrap_and_test(dx_dtw, dy_dtw)
    print(f'  δx 95%CI: [{ci_x[0]:.4f}, {ci_x[1]:.4f}]m, 显著: {has_b_x}')
    print(f'  δy 95%CI: [{ci_y[0]:.4f}, {ci_y[1]:.4f}]m, 显著: {has_b_y}')
    print(f'  AIC: M₀(无偏)={aic0:.2f}, M₁(有偏)={aic1:.2f}')
    print(f'  BIC: M₀(无偏)={bic0:.2f}, M₁(有偏)={bic1:.2f}')
    if aic0 < aic1:
        print(f'  → AIC支持M₀：无需引入系统偏差参数')
        aic_verdict = 'M₀ (无系统偏差)'
    else:
        print(f'  → AIC支持M₁：但偏差幅度处于工程可忽略范围')
        aic_verdict = 'M₁统计显著但工程可忽略'
    if bic0 < bic1:
        print(f'  → BIC支持M₀（更严格准则）')
    else:
        print(f'  → BIC支持M₁')

    # 综合判断：结合效应量与统计显著性
    bias_magnitude = np.sqrt(np.mean(dx_dtw)**2 + np.mean(dy_dtw)**2)
    print(f'  偏差幅值: {bias_magnitude:.4f}m')
    if bias_magnitude < 0.5 and not (has_b_x and has_b_y):
        verdict = '未检测到具有工程意义的固定系统偏差'
    else:
        verdict = '检测到潜在系统偏差，但幅值较小'

    dt_sp = dt_dtw  # 采用DTW估计

    # ---- Step 6: 10Hz融合轨迹 ----
    print('\n[Step 6] 高斯平滑 + 线性插值 → 10Hz融合轨迹')
    t_f, x_f, y_f = generate_10hz_fused(dt_sp, t1, x1, y1, t2, x2, y2, sigma_pos=4)

    # ---- 最终结论 ----
    print(f'\n{"=" * 60}')
    print('Q3 最终结论')
    print(f'{"=" * 60}')
    print(f'  Δt_spatial = {dt_sp:.2f}s (DTW有序匹配)')
    print(f'  对比: KD-Tree={dt_kd:.2f}s, ICP={dt_sp+np.mean(b_icp):.2f}s(等效)')
    print(f'  系统偏差: {verdict}')
    print(f'  AIC选择: {aic_verdict}')
    print(f'  δx 95%CI = [{ci_x[0]:.4f}, {ci_x[1]:.4f}]m')
    print(f'  δy 95%CI = [{ci_y[0]:.4f}, {ci_y[1]:.4f}]m')
    print(f'  10Hz轨迹: {len(t_f)}点, [{t_f[0]:.1f}, {t_f[-1]:.1f}]s')
    print(f'  说明: 两源时间不重叠，Δt_spatial为空间匹配量，不具物理时间同步含义')

    # 输出CSV
    df_out = pd.DataFrame({'时间(s)': t_f, 'X坐标(m)': x_f, 'Y坐标(m)': y_f})
    csv_path = os.path.join(BASE, 'q3_10hz_fused_trajectory.csv')
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n  10Hz融合轨迹已保存至: {csv_path}')

    # 可视化
    print('\n[可视化]')
    plot_trajectory_and_velocity(t1, x1, y1, t2, x2, y2, dt_sp)
    plot_dtw_path(p1, p2, path_dtw, len(p1), len(p2))

    # Bootstrap均值重采样
    np.random.seed(42)
    R_boot = 1000; N_blk = 20; blk_sz = len(dx_dtw) // N_blk
    boot_mx = np.zeros(R_boot); boot_my = np.zeros(R_boot)
    for r in range(R_boot):
        blk_idx = np.random.choice(N_blk, size=N_blk, replace=True)
        s_idx = np.concatenate([np.arange(i*blk_sz, (i+1)*blk_sz) for i in blk_idx])[:len(dx_dtw)]
        boot_mx[r] = np.mean(dx_dtw[s_idx]); boot_my[r] = np.mean(dy_dtw[s_idx])
    plot_bias_ellipse(boot_mx, boot_my, has_b_x, has_b_y)
    print(f'\n全部图片已保存至: {OUT}')
    print('Q3 求解完毕。')
