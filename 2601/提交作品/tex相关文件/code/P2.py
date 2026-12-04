from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
# ------------------------------ 1. 参数设置 ------------------------------
SEED = 2026
DATA_FILE = "附件1：样例数据.xlsx"
RANK_FILE = "关键指标综合评分排序.xlsx"
OUTPUT_FILE = "题二_风险预警核心结果.xlsx"
TARGET = "高血脂症二分类标签"
ACTIVITY = "活动量表总分（ADL总分+IADL总分）"
CONSTITUTIONS = [
    "平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质",
    "湿热质", "血瘀质", "气郁质", "特禀质",
]
CATEGORICAL = ["年龄组"]
BINARY = ["性别", "吸烟史", "饮酒史"]
ENGINEERED = ["非HDL胆固醇", "TG_HDL比值", "TC_HDL比值", "痰湿_低活动交互"]
class QuantileClipper(BaseEstimator, TransformerMixin):
    """在训练折内按1%和99%分位数截尾，避免数据泄漏。"""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(arr, self.lower, axis=0)
        self.high_ = np.nanquantile(arr, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
# ------------------------------ 2. 数据与特征 ------------------------------
def load_data():
    data = pd.read_excel(DATA_FILE).drop_duplicates("样本ID").copy()
    rank = pd.read_excel(RANK_FILE, sheet_name="20项综合评分排序")
    for col in data.columns:
        if col != "样本ID":
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data[data[TARGET].isin([0, 1])].reset_index(drop=True)
    return data, rank
def select_features(rank):
    """取第一问中痰湿表征得分和高血脂预警得分各前5项。"""
    part_a = rank.nlargest(5, "痰湿表征得分（0-100）")["指标"].astype(str).tolist()
    part_b = rank.nlargest(5, "高血脂预警得分（0-100）")["指标"].astype(str).tolist()
    selected = list(dict.fromkeys(part_a + part_b))
    return part_a, part_b, selected
def engineer_features(df):
    out = df.copy()
    hdl = out["HDL-C（高密度脂蛋白）"].clip(lower=0.10)
    out["非HDL胆固醇"] = out["TC（总胆固醇）"] - hdl
    out["TG_HDL比值"] = out["TG（甘油三酯）"] / hdl
    out["TC_HDL比值"] = out["TC（总胆固醇）"] / hdl
    out["痰湿_低活动交互"] = out["痰湿质"] * (100 - out[ACTIVITY].clip(0, 100)) / 100
    return out
def make_model(features, C=1.0):
    numeric = [x for x in features if x not in CATEGORICAL]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
        ("scale", StandardScaler()),
    ])
    category_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", category_pipe, CATEGORICAL),
    ])
    classifier = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=SEED)
    return Pipeline([("pre", preprocessor), ("clf", classifier)])
# ------------------------------ 3. 双阈值风险分层 ------------------------------
def constrained_threshold_search(y, probability, grid_size=199):
    """搜索满足风险率、最小组占比和阈值间隔要求的最佳双阈值。"""
    y, probability = np.asarray(y, int), np.asarray(probability, float)
    grid = np.linspace(0.001, 0.999, grid_size)
    schedules = [(0.08, 0.55, 0.97), (0.10, 0.60, 0.95), (0.12, 0.65, 0.93)]
    best = None
    for low_cap, mid_cap, high_floor in schedules:
        for t_low in grid:
            for t_high in grid[grid >= t_low + 0.10]:
                masks = [probability < t_low,
                         (probability >= t_low) & (probability < t_high),
                         probability >= t_high]
                shares = np.array([m.mean() for m in masks])
                if np.any(np.array([m.sum() for m in masks]) == 0):
                    continue
                if shares[0] < 0.08 or shares[1] < 0.08 or shares[2] < 0.20:
                    continue
                rates = np.array([y[m].mean() for m in masks])
                if not (rates[0] <= low_cap and rates[1] <= mid_cap
                        and rates[2] >= high_floor and rates[0] <= rates[1] <= rates[2]):
                    continue
                mean_prob = np.array([probability[m].mean() for m in masks])
                calibration = 1 - np.abs(mean_prob - rates).mean()
                share_score = 1 - abs(shares[0] - 0.12) / 0.12
                share_score += 1 - abs(shares[1] - 0.20) / 0.20
                objective = (0.25 * (1 - rates[0]) + 0.15 * (1 - rates[1])
                             + 0.15 * rates[2] + 0.15 * share_score
                             + 0.15 * calibration)
                candidate = (objective, t_low, t_high, rates, shares,
                             (low_cap, mid_cap, high_floor))
                if best is None or candidate[0] > best[0]:
                    best = candidate
        if best is not None:
            break
    if best is None:
        raise RuntimeError("双阈值搜索无可行解，请适当放宽风险率约束。")
    return {"目标值": best[0], "tL": best[1], "tH": best[2],
            "患病率": best[3], "组占比": best[4], "采用约束": best[5]}
def assign_risk(probability, t_low, t_high):
    return np.where(probability < t_low, "低风险",
                    np.where(probability < t_high, "中风险", "高风险"))
def evaluate(y, probability):
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"ROC-AUC": roc_auc_score(y, probability),
            "PR-AUC": average_precision_score(y, probability),
            "Brier": brier_score_loss(y, probability),
            "Accuracy": accuracy_score(y, prediction),
            "Sensitivity": recall_score(y, prediction),
            "Specificity": tn / max(tn + fp, 1),
            "Precision": precision_score(y, prediction, zero_division=0),
            "F1": f1_score(y, prediction, zero_division=0)}
# ------------------------------ 4. CART核心组合 ------------------------------
def build_cart_items(df, high_mask):
    """依据题目阈值把连续指标转换成可解释的0-1项目。"""
    items = pd.DataFrame(index=df.index)
    items["TC异常"] = (df["TC（总胆固醇）"] > 6.2).astype(int)
    items["TG异常"] = (df["TG（甘油三酯）"] > 1.7).astype(int)
    items["LDL-C异常"] = (df["LDL-C（低密度脂蛋白）"] > 3.1).astype(int)
    items["HDL-C偏低"] = (df["HDL-C（高密度脂蛋白）"] < 1.04).astype(int)
    items["空腹血糖异常"] = (df["空腹血糖"] > 6.1).astype(int)
    items["BMI超重"] = (df["BMI"] > 23.9).astype(int)
    items["血尿酸异常"] = np.where(df["性别"] == 1,
                                  df["血尿酸"] > 428, df["血尿酸"] > 357).astype(int)
    items["痰湿质≥60"] = (df["痰湿质"] >= 60).astype(int)
    items["痰湿质≥80"] = (df["痰湿质"] >= 80).astype(int)
    items["活动总分<60"] = (df[ACTIVITY] < 60).astype(int)
    items["活动总分<40"] = (df[ACTIVITY] < 40).astype(int)
    items["吸烟"] = (df["吸烟史"] == 1).astype(int)
    items["饮酒"] = (df["饮酒史"] == 1).astype(int)
    items["年龄组≥4"] = (df["年龄组"] >= 4).astype(int)
    items["高风险"] = np.asarray(high_mask, int)
    return items
def positive_paths(tree, names):
    """提取CART中全部条件均为“项目出现”的阳性路径。"""
    result, structure = [], tree.tree_
    def walk(node, path, valid):
        left, right = structure.children_left[node], structure.children_right[node]
        if left == right:
            if valid and path:
                result.append(list(dict.fromkeys(path)))
            return
        name, cut = names[structure.feature[node]], structure.threshold[node]
        walk(left, path, False)
        walk(right, path + [name] if 0.25 <= cut <= 0.75 else path,
             valid and 0.25 <= cut <= 0.75)
    walk(0, [], True)
    return result
def mine_cart_rules(items, max_rules=5):
    target = items.pop("高风险").to_numpy()
    baseline, n = target.mean(), len(target)
    records = []
    for k in (2, 3):
        for subset in combinations(items.columns, k):
            tree = DecisionTreeClassifier(max_depth=k, min_samples_leaf=20,
                                          class_weight="balanced", random_state=SEED)
            tree.fit(items[list(subset)], target)
            for rule in positive_paths(tree, list(subset)):
                if len(rule) != k:
                    continue
                mask = items[rule].all(axis=1).to_numpy()
                cover, high = int(mask.sum()), int(target[mask].sum())
                confidence = high / cover if cover else 0
                support = high / n
                lift = confidence / max(baseline, 1e-12)
                complement = target[~mask].mean() if (~mask).sum() else baseline
                risk_gain = confidence - complement
                p1, p2 = target[mask].mean(), target[~mask].mean()
                gini0 = 2 * baseline * (1 - baseline)
                gini_gain = gini0 - cover / n * 2 * p1 * (1 - p1)
                gini_gain -= (n - cover) / n * 2 * p2 * (1 - p2)
                if cover >= 20 and confidence >= max(0.70, baseline + 0.05) and lift > 1.10:
                    records.append([" + ".join(rule), k, cover, high, support,
                                    confidence, lift, risk_gain, gini_gain])
    columns = ["核心组合", "条件数", "覆盖人数", "高风险人数", "支持度",
               "置信度", "提升度", "风险增量", "基尼增益"]
    if not records:
        return pd.DataFrame(columns=columns + ["综合得分"])
    result = pd.DataFrame(records, columns=columns).drop_duplicates("核心组合")
    for col in ["基尼增益", "风险增量", "支持度"]:
        result[col + "_标准化"] = result[col] / max(result[col].max(), 1e-12)
    result["综合得分"] = (0.45 * result["基尼增益_标准化"]
                        + 0.35 * result["风险增量_标准化"]
                        + 0.20 * result["支持度_标准化"])
    return result.nlargest(max_rules, "综合得分")[columns + ["综合得分"]]
# ------------------------------ 5. 主程序 ------------------------------
def main():
    raw, rank = load_data()
    data = engineer_features(raw)
    part_a, part_b, selected = select_features(rank)
    features = list(dict.fromkeys(selected + CONSTITUTIONS + CATEGORICAL + BINARY + ENGINEERED))
    missing = [x for x in features if x not in data.columns]
    if missing:
        raise ValueError(f"缺少模型变量：{missing}")
    y = data[TARGET].astype(int)
    index = np.arange(len(data))
    train, temp = train_test_split(index, test_size=0.40, stratify=y, random_state=SEED)
    valid, test = train_test_split(temp, test_size=0.50,
                                  stratify=y.iloc[temp], random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(make_model(features), {"clf__C": np.logspace(-2, 1, 9)},
                          scoring="neg_log_loss", cv=cv, n_jobs=1)
    search.fit(data.loc[train, features], y.iloc[train])
    best_c = float(search.best_params_["clf__C"])
    dev = np.concatenate([train, valid])
    template = make_model(features, best_c)
    oof_probability = cross_val_predict(template, data.loc[dev, features], y.iloc[dev],
                                        cv=cv, method="predict_proba")[:, 1]
    threshold = constrained_threshold_search(y.iloc[dev], oof_probability)
    model = make_model(features, best_c).fit(data.loc[dev, features], y.iloc[dev])
    test_probability = model.predict_proba(data.loc[test, features])[:, 1]
    all_probability = model.predict_proba(data[features])[:, 1]
    all_level = assign_risk(all_probability, threshold["tL"], threshold["tH"])
    performance = pd.DataFrame([evaluate(y.iloc[test], test_probability)])
    threshold_table = pd.DataFrame([{
        "低中阈值tL": threshold["tL"], "中高阈值tH": threshold["tH"],
        "低风险患病率": threshold["患病率"][0],
        "中风险患病率": threshold["患病率"][1],
        "高风险患病率": threshold["患病率"][2],
    }])
    predictions = pd.DataFrame({"样本ID": data["样本ID"], "实际标签": y,
                                "预测概率": all_probability, "风险等级": all_level})
    names = model.named_steps["pre"].get_feature_names_out()
    coefficients = model.named_steps["clf"].coef_.ravel()
    odds_ratio = pd.DataFrame({"变量": names, "标准化系数": coefficients,
                               "OR": np.exp(coefficients)})
    odds_ratio["绝对系数"] = odds_ratio["标准化系数"].abs()
    odds_ratio = odds_ratio.sort_values("绝对系数", ascending=False)
    mask = data["体质标签"] == 5
    cart_items = build_cart_items(data.loc[mask], all_level[mask.to_numpy()] == "高风险")
    cart_rules = mine_cart_rules(cart_items)
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        performance.to_excel(writer, sheet_name="模型性能", index=False)
        threshold_table.to_excel(writer, sheet_name="风险阈值", index=False)
        predictions.to_excel(writer, sheet_name="全部样本风险", index=False)
        odds_ratio.to_excel(writer, sheet_name="Logistic_OR", index=False)
        cart_rules.to_excel(writer, sheet_name="CART核心组合", index=False)
        pd.DataFrame({"痰湿表征指标": pd.Series(part_a),
                      "高血脂预警指标": pd.Series(part_b)}).to_excel(
                          writer, sheet_name="入模指标", index=False)
    print(f"运行完成：{Path(OUTPUT_FILE).resolve()}")
if __name__ == "__main__":
    main()
