import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
# ------------------------------ 1. 模型参数 ------------------------------
DATA_FILE = "附件1：样例数据.xlsx"
RISK_FILE = "题二_风险预警核心结果.xlsx"
OUTPUT_FILE = "题三_干预优化核心结果.xlsx"
SAMPLE_IDS = [1, 2, 3]
ACTIVITY = "活动量表总分（ADL总分+IADL总分）"
@dataclass(frozen=True)
class Config:
    months: int = 6
    budget: int = 2000
    weeks: int = 4
    score_digits: int = 2
    alpha_tcm: float = 0.03
    weight_low: float = 0.80
    weight_high: float = 0.80
    tcm_cost: tuple = (30, 80, 130)
    activity_cost: tuple = (3, 5, 8)
    duration: tuple = (10, 20, 30)
    frequencies: tuple = tuple(range(1, 11))
CFG = Config()
@dataclass
class Node:
    score: float
    cost: int
    previous: object = None
    action: object = None
    reduction: float = 0.0
    month_cost: int = 0
    training_count: int = 0
    changes: int = 0
@dataclass
class Result:
    patient_id: int
    initial_score: float
    probability: float
    risk_level: str
    weight: float
    activity_max: int
    age_max: int
    ability_max: int
    best: Node
    path: list
    pareto: pd.DataFrame
    objective: float
# ------------------------------ 2. 数据与约束 ------------------------------
def load_patients():
    data = pd.read_excel(DATA_FILE).drop_duplicates("样本ID").copy()
    risk = pd.read_excel(RISK_FILE, sheet_name="全部样本风险")
    threshold = pd.read_excel(RISK_FILE, sheet_name="风险阈值").iloc[0]
    risk = risk[["样本ID", "预测概率", "风险等级"]]
    patients = data[data["体质标签"] == 5].merge(risk, on="样本ID", how="left")
    if patients[["预测概率", "风险等级"]].isna().any().any():
        raise ValueError("部分痰湿质患者缺少第二问风险预测结果。")
    return patients, (float(threshold["低中阈值tL"]), float(threshold["中高阈值tH"]))
def tcm_max(score):
    """按月初痰湿积分给出允许的最高中医调理等级。"""
    if score <= 58:
        return 1
    if score < 62:
        return 2
    return 3
def activity_limits(age_group, activity_score):
    age_max = 3 if age_group <= 2 else (2 if age_group <= 4 else 1)
    ability_max = 1 if activity_score < 40 else (2 if activity_score < 60 else 3)
    return min(age_max, ability_max), age_max, ability_max
def risk_weight(probability, thresholds, cfg):
    low, high = thresholds
    if probability < low:
        return cfg.weight_low
    if probability >= high:
        return cfg.weight_high
    ratio = (probability - low) / max(high - low, 1e-12)
    return cfg.weight_low + ratio * (cfg.weight_high - cfg.weight_low)
@lru_cache(maxsize=None)
def cached_actions(u_max, v_max, alpha_tcm, weeks, tcm_cost, activity_cost, frequencies):
    """枚举单月可行动作：(中医等级,活动强度,周频次,月降幅,月成本)。"""
    actions = []
    for u in range(1, u_max + 1):
        for v in range(1, v_max + 1):
            for frequency in frequencies:
                activity_effect = 0.0
                if frequency >= 5:
                    activity_effect = 0.03 * (v - 1) + 0.01 * (frequency - 5)
                reduction = alpha_tcm * (u - 1) + activity_effect
                cost = tcm_cost[u - 1] + weeks * frequency * activity_cost[v - 1]
                actions.append((u, v, frequency, round(reduction, 10), int(cost)))
    return tuple(actions)
def enumerate_actions(score, activity_max, cfg):
    return cached_actions(tcm_max(score), activity_max, round(cfg.alpha_tcm, 6),
                          cfg.weeks, cfg.tcm_cost, cfg.activity_cost, cfg.frequencies)
# ------------------------------ 3. 动态规划与Pareto剪枝 ------------------------------
def better_duplicate(a, b):
    """同积分、同成本时优先选择训练次数少且方案变化少的节点。"""
    return min((a, b), key=lambda x: (x.training_count, x.changes, x.action))
def pareto_prune(candidates):
    """按未来可用中医等级分层，再删除积分和成本均被支配的状态。"""
    groups = {1: [], 2: [], 3: []}
    for node in candidates.values():
        groups[tcm_max(node.score)].append(node)
    kept = []
    for nodes in groups.values():
        best_cost = math.inf
        for node in sorted(nodes, key=lambda x: (x.score, x.cost, x.training_count, x.changes)):
            if node.cost < best_cost:
                kept.append(node)
                best_cost = node.cost
    return kept
def terminal_pareto(nodes):
    kept, best_cost = [], math.inf
    for node in sorted(nodes, key=lambda x: (x.score, x.cost)):
        if node.cost < best_cost:
            kept.append(node)
            best_cost = node.cost
    return kept
def backtrack(node, cfg):
    nodes = []
    while node.previous is not None:
        nodes.append(node)
        node = node.previous
    rows = []
    for month, current in enumerate(reversed(nodes), 1):
        u, v, frequency = current.action
        rows.append({
            "月份": month, "月初积分": current.previous.score,
            "中医等级": u, "活动强度": v, "周频次": frequency,
            "单次时长": cfg.duration[v - 1], "月降幅": current.reduction,
            "月成本": current.month_cost, "累计成本": current.cost,
            "月末积分": current.score,
        })
    return rows
def optimize_patient(row, thresholds, cfg=CFG):
    initial = float(row["痰湿质"])
    patient_id = int(row["样本ID"])
    probability = float(row["预测概率"])
    weight = risk_weight(probability, thresholds, cfg)
    activity_max, age_max, ability_max = activity_limits(
        int(row["年龄组"]), float(row[ACTIVITY]))
    states = [Node(round(initial, cfg.score_digits), 0)]
    for _ in range(cfg.months):
        candidates = {}
        for state in states:
            for u, v, frequency, reduction, month_cost in enumerate_actions(
                    state.score, activity_max, cfg):
                new_cost = state.cost + month_cost
                if new_cost > cfg.budget:
                    continue
                new_score = round(state.score * (1 - reduction), cfg.score_digits)
                action = (u, v, frequency)
                node = Node(new_score, new_cost, state, action, reduction, month_cost,
                            state.training_count + cfg.weeks * frequency,
                            state.changes + int(state.action is not None and state.action != action))
                key = (new_score, new_cost)
                candidates[key] = node if key not in candidates else better_duplicate(
                    candidates[key], node)
        if not candidates:
            raise RuntimeError(f"患者{patient_id}不存在可行方案。")
        states = pareto_prune(candidates)
    objective = lambda n: (weight * n.score / initial
                           + (1 - weight) * n.cost / cfg.budget)
    best = min(states, key=lambda n: (objective(n), n.cost, n.score,
                                      n.training_count, n.changes))
    front = terminal_pareto(states)
    pareto = pd.DataFrame({"总成本": [n.cost for n in front],
                           "期末积分": [n.score for n in front],
                           "目标值": [objective(n) for n in front],
                           "是否推荐": [n is best for n in front]})
    return Result(patient_id, initial, probability, str(row["风险等级"]), weight,
                  activity_max, age_max, ability_max, best, backtrack(best, cfg),
                  pareto, float(objective(best)))
# ------------------------------ 4. 解释与汇总 ------------------------------
def shapley_effect(result, cfg):
    """把总积分下降量分配给中医调理与活动干预。"""
    initial = result.initial_score
    tcm_only, activity_only = initial, initial
    for step in result.path:
        u, v, frequency = step["中医等级"], step["活动强度"], step["周频次"]
        tcm_rate = cfg.alpha_tcm * (u - 1)
        activity_rate = 0 if frequency < 5 else 0.03 * (v - 1) + 0.01 * (frequency - 5)
        tcm_only *= 1 - tcm_rate
        activity_only *= 1 - activity_rate
    full = result.best.score
    phi_tcm = 0.5 * ((initial - tcm_only) + (activity_only - full))
    phi_activity = 0.5 * ((initial - activity_only) + (tcm_only - full))
    scale = (initial - full) / max(phi_tcm + phi_activity, 1e-12)
    return {"患者ID": result.patient_id,
            "中医贡献": max(phi_tcm * scale, 0),
            "活动贡献": max(phi_activity * scale, 0)}
def summarize(result):
    path = pd.DataFrame(result.path)
    return {"患者ID": result.patient_id, "初始积分": result.initial_score,
            "风险概率": result.probability, "风险等级": result.risk_level,
            "疗效权重": result.weight, "最大活动强度": result.activity_max,
            "期末积分": result.best.score,
            "六个月下降率": 1 - result.best.score / result.initial_score,
            "总成本": result.best.cost, "预算使用率": result.best.cost / CFG.budget,
            "平均中医等级": path["中医等级"].mean(),
            "平均活动强度": path["活动强度"].mean(),
            "平均周频次": path["周频次"].mean(), "目标函数值": result.objective}
def weight_sensitivity(sample_rows, thresholds):
    records = []
    for weight in [0.50, 0.60, 0.70, 0.80, 0.90]:
        cfg = replace(CFG, weight_low=weight, weight_high=weight)
        for _, row in sample_rows.iterrows():
            result = optimize_patient(row, thresholds, cfg)
            records.append({"患者ID": result.patient_id, "疗效权重": weight,
                            "期末积分": result.best.score, "总成本": result.best.cost,
                            "下降率": 1 - result.best.score / result.initial_score,
                            "目标函数值": result.objective})
    return pd.DataFrame(records)
# ------------------------------ 5. 主程序 ------------------------------
def main():
    patients, thresholds = load_patients()
    results, summary_rows, monthly_rows, pareto_rows, shapley_rows = {}, [], [], [], []
    for _, row in patients.sort_values("样本ID").iterrows():
        result = optimize_patient(row, thresholds)
        results[result.patient_id] = result
        summary_rows.append(summarize(result))
        shapley_rows.append(shapley_effect(result, CFG))
        monthly_rows.extend([{"患者ID": result.patient_id, **x} for x in result.path])
        if result.patient_id in SAMPLE_IDS:
            pareto_rows.extend([{"患者ID": result.patient_id, **x}
                                for x in result.pareto.to_dict("records")])
    summary = pd.DataFrame(summary_rows)
    monthly = pd.DataFrame(monthly_rows)
    samples = patients[patients["样本ID"].isin(SAMPLE_IDS)]
    sensitivity = weight_sensitivity(samples, thresholds)
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="患者最优汇总", index=False)
        monthly.to_excel(writer, sheet_name="全部逐月方案", index=False)
        monthly[monthly["患者ID"].isin(SAMPLE_IDS)].to_excel(
            writer, sheet_name="样本1至3方案", index=False)
        pd.DataFrame(pareto_rows).to_excel(writer, sheet_name="样本Pareto前沿", index=False)
        pd.DataFrame(shapley_rows).to_excel(writer, sheet_name="疗效Shapley分解", index=False)
        sensitivity.to_excel(writer, sheet_name="权重敏感性", index=False)
    print(f"运行完成：{Path(OUTPUT_FILE).resolve()}")
if __name__ == "__main__":
    main()
