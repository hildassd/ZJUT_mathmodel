import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, LogisticRegressionCV
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, roc_auc_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 2026
DATA_FILE = "附件1：样例数据.xlsx"
OUTPUT_FILE = "第一题核心结果.xlsx"
PHLEGM, DISEASE, LABEL = "痰湿质", "高血脂症二分类标签", "体质标签"

CONSTITUTIONS = [
    "平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质",
    "湿热质", "血瘀质", "气郁质", "特禀质"
]
NAME_MAP = {i + 1: x for i, x in enumerate(CONSTITUTIONS)}
FEATURES = [
    "ADL用厕", "ADL吃饭", "ADL步行", "ADL穿衣", "ADL洗澡", "ADL总分",
    "IADL购物", "IADL做饭", "IADL理财", "IADL交通", "IADL服药", "IADL总分",
    "活动量表总分（ADL总分+IADL总分）", "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）", "TG（甘油三酯）", "TC（总胆固醇）",
    "空腹血糖", "血尿酸", "BMI"
]
WINSOR = ["HDL-C（高密度脂蛋白）", "LDL-C（低密度脂蛋白）",
          "TG（甘油三酯）", "TC（总胆固醇）", "空腹血糖", "血尿酸", "BMI"]


def load_and_prepare(path):
    """读取数据，对7项生化指标进行1%～99%分位截尾。"""
    df = pd.read_excel(path)
    df.columns = [str(c).strip().replace("\n", "") for c in df.columns]
    required = set(FEATURES + CONSTITUTIONS +
                   ["样本ID", LABEL, DISEASE, "年龄组", "性别", "吸烟史", "饮酒史"])
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"缺少字段：{sorted(missing)}")
    cols = FEATURES + CONSTITUTIONS + [DISEASE, LABEL, "年龄组", "性别", "吸烟史", "饮酒史"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    for col in WINSOR:
        low, high = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(low, high)
    X = df[FEATURES]
    return df, X, df[PHLEGM].to_numpy(float), df[DISEASE].to_numpy(int)


def data_check(df):
    """保留附录所需的主要质量检查。"""
    adl = ["ADL用厕", "ADL吃饭", "ADL步行", "ADL穿衣", "ADL洗澡"]
    iadl = ["IADL购物", "IADL做饭", "IADL理财", "IADL交通", "IADL服药"]
    maximum_label = np.argmax(df[CONSTITUTIONS].to_numpy(float), axis=1) + 1
    rows = {
        "缺失值": df.isna().sum().sum(),
        "重复ID": df["样本ID"].duplicated().sum(),
        "ADL加总错误": (df[adl].sum(axis=1) != df["ADL总分"]).sum(),
        "IADL加总错误": (df[iadl].sum(axis=1) != df["IADL总分"]).sum(),
        "活动总分错误": ((df["ADL总分"] + df["IADL总分"]) !=
                         df["活动量表总分（ADL总分+IADL总分）"]).sum(),
        "体质标签不一致": (maximum_label != df[LABEL]).sum()
    }
    return pd.DataFrame({"检查项目": rows.keys(), "异常数量": rows.values()}), maximum_label


def spearman_analysis(X, y):
    rows = []
    for col in FEATURES:
        rho, p = spearmanr(X[col], y, nan_policy="omit")
        rows.append([col, rho, abs(rho), p, "是" if p < 0.05 else "否"])
    return pd.DataFrame(rows, columns=["指标", "Spearman系数", "绝对Spearman系数", "P值", "P<0.05"])


def lasso_analysis(X, y):
    """LassoCV筛选痰湿指标，并用十折预测评价泛化误差。"""
    cv = KFold(10, shuffle=True, random_state=SEED)
    model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("std", StandardScaler()),
        ("lasso", LassoCV(alphas=np.logspace(-4, 1.5, 180), cv=cv,
                          max_iter=50000, random_state=SEED))
    ]).fit(X, y)
    alpha = float(model.named_steps["lasso"].alpha_)
    coef = model.named_steps["lasso"].coef_
    eval_model = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("std", StandardScaler()),
        ("lasso", Lasso(alpha=alpha, max_iter=50000))
    ])
    pred = cross_val_predict(eval_model, X, y, cv=cv)
    result = pd.DataFrame({"指标": FEATURES, "LASSO系数": coef,
                           "绝对LASSO系数": abs(coef)})
    metrics = pd.DataFrame({
        "指标": ["最优alpha", "十折CV_R2", "十折CV_RMSE", "十折CV_MAE"],
        "数值": [alpha, r2_score(y, pred), np.sqrt(mean_squared_error(y, pred)),
                 mean_absolute_error(y, pred)]
    })
    return result, metrics


def logistic_analysis(X, y):
    """L1-Logistic筛选高血脂预警指标并在20%测试集评价。"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("std", StandardScaler()),
        ("logit", LogisticRegressionCV(
            Cs=np.logspace(-3, 3, 20), cv=cv, penalty="l1", solver="liblinear",
            scoring="roc_auc", max_iter=10000, random_state=SEED))
    ]).fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    coef = pipe.named_steps["logit"].coef_.ravel()
    result = pd.DataFrame({
        "指标": FEATURES, "Logistic系数": coef, "绝对Logistic系数": abs(coef),
        "OR": np.exp(coef),
        "风险方向": np.where(coef > 0, "危险因素", np.where(coef < 0, "保护因素", "零"))
    })
    metrics = pd.DataFrame({
        "指标": ["最优C", "AUC", "准确率", "灵敏度", "特异度", "精确率", "F1"],
        "数值": [float(pipe.named_steps["logit"].C_[0]), roc_auc_score(y_test, prob),
                 accuracy_score(y_test, pred), tp / (tp + fn), tn / (tn + fp),
                 precision_score(y_test, pred), f1_score(y_test, pred)]
    })
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["实际0", "实际1"],
                      columns=["预测0", "预测1"])
    return result, metrics, cm


def unit(x):
    x = np.abs(np.nan_to_num(np.asarray(x, float)))
    return x / x.max() if x.max() > 0 else np.zeros_like(x)


def composite_score(sp, la, lg):
    """综合分=25%Spearman+25%LASSO+50%Logistic。"""
    out = sp[["指标", "Spearman系数", "绝对Spearman系数", "P值"]].merge(
        la, on="指标").merge(lg, on="指标")
    a, b, c = unit(out["绝对Spearman系数"]), unit(out["绝对LASSO系数"]), unit(out["绝对Logistic系数"])
    out["痰湿表征得分"] = 50 * (a + b)
    out["高血脂预警得分"] = 100 * c
    out["综合评分"] = 25 * a + 25 * b + 50 * c
    out = out.sort_values("综合评分", ascending=False).reset_index(drop=True)
    out.insert(0, "排名", np.arange(1, len(out) + 1))
    return out


def group_prevalence(df, labels, title):
    temp = pd.DataFrame({"标签": labels.astype(int), "患病": df[DISEASE].astype(int)})
    overall = temp["患病"].mean()
    g = temp.groupby("标签")["患病"].agg(["size", "sum", "mean"]).reindex(range(1, 10))
    g = g.reset_index().rename(columns={"size": "样本量", "sum": "确诊数", "mean": "患病率"})
    g.insert(0, "分组方式", title)
    g["体质"] = g["标签"].map(NAME_MAP)
    g["风险提升度"] = g["患病率"] / overall
    return g


def logistic_mle(X, y):
    """无惩罚Logistic极大似然估计及Wald推断。"""
    def loss(beta):
        z = X @ beta
        return np.sum(np.logaddexp(0, z) - y * z)

    def grad(beta):
        return X.T @ (expit(X @ beta) - y)

    fit = minimize(loss, np.zeros(X.shape[1]), jac=grad, method="BFGS",
                   options={"maxiter": 5000, "gtol": 1e-8})
    beta = fit.x
    prob = expit(X @ beta)
    weight = np.clip(prob * (1 - prob), 1e-10, None)
    covariance = np.linalg.pinv(X.T @ (X * weight[:, None]))
    se = np.sqrt(np.clip(np.diag(covariance), 0, None))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    return beta, se, z, 2 * norm.sf(abs(z)), prob


def vif_table(design):
    X = design.to_numpy(float)
    rows = []
    for j, name in enumerate(design.columns):
        r2 = LinearRegression().fit(np.delete(X, j, axis=1), X[:, j]).score(
            np.delete(X, j, axis=1), X[:, j])
        rows.append([name, np.inf if r2 >= 1 else 1 / (1 - r2)])
    return pd.DataFrame(rows, columns=["变量", "VIF"]).sort_values("VIF", ascending=False)


def constitution_analysis(df):
    """控制年龄、性别、吸烟和饮酒，计算九体质OR及相对贡献度。"""
    scores = df[CONSTITUTIONS].fillna(df[CONSTITUTIONS].median())
    zscores = pd.DataFrame(StandardScaler().fit_transform(scores), columns=CONSTITUTIONS)
    age = pd.get_dummies(df["年龄组"].astype(int), prefix="年龄组", drop_first=True, dtype=float)
    controls = df[["性别", "吸烟史", "饮酒史"]].astype(float)
    design = pd.concat([zscores, age, controls], axis=1)
    X = np.column_stack([np.ones(len(df)), design.to_numpy(float)])
    y = df[DISEASE].to_numpy(int)
    beta, se, z, p, prob = logistic_mle(X, y)
    names = ["常数项"] + design.columns.tolist()
    table = pd.DataFrame({"变量": names, "系数": beta, "标准误": se, "Z值": z,
                          "P值": p, "OR": np.exp(beta),
                          "CI下限": np.exp(beta - 1.96 * se),
                          "CI上限": np.exp(beta + 1.96 * se)})
    body = table[table["变量"].isin(CONSTITUTIONS)].copy().rename(columns={"变量": "体质"})
    body["相对贡献度(%)"] = abs(body["系数"]) / abs(body["系数"]).sum() * 100
    body["风险方向"] = np.where(body["系数"] > 0, "风险增加", "风险降低")
    body = body.sort_values("相对贡献度(%)", ascending=False).reset_index(drop=True)
    body.insert(0, "排名", np.arange(1, 10))
    metrics = pd.DataFrame({"指标": ["全样本AUC", "对数似然"],
                            "数值": [roc_auc_score(y, prob), -np.sum(np.logaddexp(0, X @ beta) - y * (X @ beta))]})
    return body, vif_table(design), metrics


def main():
    df, X, y_phlegm, y_disease = load_and_prepare(DATA_FILE)
    quality, maximum_label = data_check(df)
    sp = spearman_analysis(X, y_phlegm)
    la, la_metrics = lasso_analysis(X, y_phlegm)
    lg, lg_metrics, cm = logistic_analysis(X, y_disease)
    score = composite_score(sp, la, lg)
    prev_original = group_prevalence(df, df[LABEL].to_numpy(), "原始标签")
    prev_maximum = group_prevalence(df, maximum_label, "最大积分标签")
    body, vif, body_metrics = constitution_analysis(df)
    rho, p = spearmanr(prev_original["患病率"], prev_maximum["患病率"])
    sensitivity = pd.DataFrame({"统计量": ["排序Spearman系数", "P值"], "数值": [rho, p]})

    with pd.ExcelWriter(OUTPUT_FILE) as writer:
        for name, table in {
            "数据质量": quality, "Spearman": sp, "LASSO": la,
            "LASSO评价": la_metrics, "高血脂Logistic": lg,
            "高血脂评价": lg_metrics, "混淆矩阵": cm.reset_index(),
            "综合评分": score, "原始标签患病率": prev_original,
            "最大积分标签患病率": prev_maximum, "九体质OR贡献": body,
            "九体质评价": body_metrics, "VIF": vif, "标签敏感性": sensitivity
        }.items():
            table.to_excel(writer, sheet_name=name, index=False)

    print(score[["排名", "指标", "综合评分"]].head(10).to_string(index=False))
    print(body[["排名", "体质", "相对贡献度(%)", "风险方向"]].to_string(index=False))


if __name__ == "__main__":
    main()
