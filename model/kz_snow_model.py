#!/usr/bin/env python3
"""
哈萨克斯坦北部小麦：冬季积雪能否提升早期估产？——建模与分析脚本

输入
  --features  GEE 导出的 kz_oblast_features_2001_2024.csv（由 gee/kz_wheat_features.js 生成）
  --yields    你整理的产量表 CSV，至少三列：oblast, year, yield_t_ha
              oblast 可以用统计局的写法，在下面 NAME_MAP 里对应到 GAUL 州名

输出（--out 目录）
  predictions_loyo.csv   逐年留一交叉验证的逐条预测
  skill_loyo.csv         各预报时点 × 特征组 × 模型的精度，含按年份 bootstrap 的 95% 置信区间
  gain_loyo.csv          加入积雪 / 土壤水后的技能提升（配对 bootstrap）
  skill_holdout.csv      时间外推检验（训练 < HOLDOUT_FROM，测试 ≥ HOLDOUT_FROM）
  correlations.csv       积雪—土壤水—产量距平的相关与偏相关
  importance_jun.csv     6 月预报时点的置换重要性（描述性）
  case_years.csv         干旱年个案
  fig_*.png              论文用图（300 dpi）

用法
  python kz_snow_model.py --features kz_oblast_features_2001_2024.csv \
                          --yields kz_wheat_yield.csv --out results
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. 配置（按你的数据修改）
# =============================================================================
# 研究区：GAUL 2015 州名（已在 GEE Console 核对：GAUL 用俄文音译）
STUDY_OBLASTS = ["Akmolinskaya", "Kustanayskaya", "Severo-kazachstanskaya"]

# 产量表里的州名 → GAUL 州名。左边按你的产量表写法补充即可
NAME_MAP = {
    "Akmola": "Akmolinskaya", "Aqmola": "Akmolinskaya", "Акмолинская": "Akmolinskaya",
    "Kostanay": "Kustanayskaya", "Qostanay": "Kustanayskaya", "Костанайская": "Kustanayskaya",
    "North Kazakhstan": "Severo-kazachstanskaya", "Soltustik Kazakhstan": "Severo-kazachstanskaya",
    "Северо-Казахстанская": "Severo-kazachstanskaya",
}

SNOW = ["swe_max_mm", "swe_sum_mmday", "swe_mar_mm", "snow_days_mar_may", "melt_doy", "modis_snow_frac"]
SOIL = ["sm1_apr", "sm2_apr", "sm3_apr", "sm1_may", "sm2_may", "sm3_may"]
ERA5_ONLY = False   # --era5-only：不用 NDVI 和 MODIS 积雪（长序列检验 1995–2025）
WEATHER = ["prcp", "tmax", "tmean", "gdd0", "hotdays30"]

# 预报时点：只用截至该月底已经能拿到的数据
CUTOFF_MONTHS = {
    "Apr": ["apr"],                                # 播种前：只有冬季积雪、4 月土壤水和 4 月气象
    "May": ["apr", "may"],
    "Jun": ["apr", "may", "jun"],
    "Jul": ["apr", "may", "jun", "jul"],
    "Aug": ["apr", "may", "jun", "jul", "aug"],   # 接近全季，作参照
}


def base_features(cutoff):
    return weather_features(cutoff) + rs_features(cutoff)


def rs_features(cutoff):
    if ERA5_ONLY:
        return []
    months = [m for m in CUTOFF_MONTHS[cutoff] if m != "apr"]
    return [f"ndvi_{m}" for m in months] + (["ndvi_max_may_aug"] if cutoff == "Aug" else [])


def snow_features(cutoff):
    """截至该月底已知的积雪特征。4 月底时 3–5 月积雪天数还不完整，不用；不用 MODIS 时去掉 MODIS 积雪比例。"""
    cols = list(SNOW)
    if cutoff == "Apr":
        cols.remove("snow_days_mar_may")
    if ERA5_ONLY:
        cols.remove("modis_snow_frac")
    return cols


def soil_features(cutoff):
    return [c for c in SOIL if c.endswith("_apr") or cutoff != "Apr"]


def weather_features(cutoff):
    return [f"{v}_{m}" for m in CUTOFF_MONTHS[cutoff] for v in WEATHER]


FEATURE_SETS = {
    "RS only": rs_features,                # 只用遥感（NDVI）
    "Weather only": weather_features,      # 只用气象
    "Base": lambda c: base_features(c),    # 遥感 + 气象
    "Base+Snow": lambda c: base_features(c) + snow_features(c),
    "Base+Soil": lambda c: base_features(c) + soil_features(c),
    "Base+Snow+Soil": lambda c: base_features(c) + snow_features(c) + soil_features(c),
    "Base+Peak SWE": lambda c: base_features(c) + ["swe_max_mm"],   # 单一积雪指标：区分"没有信号"和"变量太多稀释"
    "Snow only": snow_features,
    "Snow+Soil only": lambda c: snow_features(c) + soil_features(c),
}

# 配对比较：(名称, 新特征组, 对照特征组)
COMPARISONS = [
    ("Snow over Base", "Base+Snow", "Base"),
    ("Soil over Base", "Base+Soil", "Base"),
    ("Snow over Base+Soil", "Base+Snow+Soil", "Base+Soil"),
    ("Peak SWE over Base", "Base+Peak SWE", "Base"),
    ("RS over Weather", "Base", "Weather only"),     # 在气象之上加遥感
    ("Weather over RS", "Base", "RS only"),          # 在遥感之上加气象
]


def make_models(seed, groups=None):
    # 样本量小（约 70 行），模型保持简单，超参数固定，避免在测试年份上调参。
    # Ridge 的惩罚系数用内层交叉验证选，内层也按年份分组（同一年的三个州不会分到不同折），避免泄漏。
    inner = list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups)) if groups is not None else None
    return {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30), cv=inner)),
        "RF": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                    random_state=seed, n_jobs=1),
        "GBM": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=2,
                                         subsample=0.8, random_state=seed),
    }


# =============================================================================
# 2. 数据
# =============================================================================
def load_data(features_csv, yields_csv, oblasts):
    feats = pd.read_csv(features_csv).rename(columns={"ADM1_NAME": "oblast"})
    ylds = pd.read_csv(yields_csv)
    missing = {"oblast", "year", "yield_t_ha"} - set(ylds.columns)
    if missing:
        raise SystemExit(f"产量表缺少列：{sorted(missing)}（需要 oblast, year, yield_t_ha）")
    ylds["oblast"] = ylds["oblast"].astype(str).str.strip().map(lambda s: NAME_MAP.get(s, s))
    feats["year"] = feats["year"].astype(int)
    ylds["year"] = ylds["year"].astype(int)

    df = feats.merge(ylds[["oblast", "year", "yield_t_ha"]], on=["oblast", "year"], how="inner")
    df = df[df["oblast"].isin(oblasts)].dropna(subset=["yield_t_ha"])
    found = sorted(df["oblast"].unique())
    lost = sorted(set(oblasts) - set(found))
    if lost:
        print(f"[警告] 这些州在合并后没有数据，请检查 NAME_MAP 或州名拼写：{lost}")
        print(f"       特征表里的州名：{sorted(feats['oblast'].unique())}")
    if df.empty:
        raise SystemExit("合并后没有数据。")
    print(f"数据：{len(df)} 行，{len(found)} 个州，{df['year'].min()}–{df['year'].max()} 年")
    return df.sort_values(["oblast", "year"]).reset_index(drop=True)


def fit_trend(train):
    """每个州单独拟合线性趋势（只用训练年份），代表技术进步。"""
    coefs = {}
    for ob, g in train.groupby("oblast"):
        if g["year"].nunique() >= 3:
            coefs[ob] = np.polyfit(g["year"], g["yield_t_ha"], 1)
        else:
            coefs[ob] = np.array([0.0, g["yield_t_ha"].mean()])
    return coefs


def trend_of(coefs, d):
    return np.array([np.polyval(coefs[o], y) for o, y in zip(d["oblast"], d["year"])])


def zscore_within_oblast(train, test, cols):
    """特征转成州内标准化距平，均值和标准差只用训练年份计算；缺失值填 0（即训练均值）。"""
    mu = train.groupby("oblast")[cols].mean()
    sd = train.groupby("oblast")[cols].std(ddof=0).replace(0, np.nan)

    def z(d):
        a = (d[cols].to_numpy(float) - mu.loc[d["oblast"]].to_numpy()) / sd.loc[d["oblast"]].to_numpy()
        return np.nan_to_num(a, nan=0.0)

    return z(train), z(test)


# =============================================================================
# 3. 交叉验证
# =============================================================================
# 4 月底还没有 NDVI；"只用遥感"在 4 月底没有意义
SKIP_SETS = {"Apr": ("RS only",)}


def run_splits(df, splits, model_names, seed):
    rows = []
    warned = set()
    for split_name, tr_mask in splits:
        tr, te = df[tr_mask], df[~tr_mask]
        coefs = fit_trend(tr)
        y_tr = tr["yield_t_ha"].to_numpy() - trend_of(coefs, tr)
        te_trend = trend_of(coefs, te)
        for cutoff in CUTOFF_MONTHS:
            for fs_name, fs_fn in FEATURE_SETS.items():
                cols = [c for c in fs_fn(cutoff) if c in df.columns]
                absent = sorted(set(fs_fn(cutoff)) - set(cols) - warned)
                if absent:
                    print(f"[警告] 特征表缺少这些列，已跳过：{absent}")
                    warned.update(absent)
                if fs_name in SKIP_SETS.get(cutoff, ()) or not cols:
                    continue
                X_tr, X_te = zscore_within_oblast(tr, te, cols)
                models = make_models(seed, groups=tr["year"].to_numpy())
                preds = {}
                for m_name in model_names:
                    model = models[m_name]
                    model.fit(X_tr, y_tr)
                    preds[m_name] = model.predict(X_te)
                if len(model_names) > 1:
                    # 事先规定的主模型：三个模型预测的简单平均，不根据检验结果挑模型
                    preds["Mean"] = np.mean([preds[m] for m in model_names], axis=0)
                for m_name, pred in preds.items():
                    for i, (ob, yr, obs) in enumerate(zip(te["oblast"], te["year"], te["yield_t_ha"])):
                        rows.append({
                            "split": split_name, "cutoff": cutoff, "feature_set": fs_name, "model": m_name,
                            "oblast": ob, "year": yr, "trend": te_trend[i],
                            "obs_yield": obs, "obs_anom": obs - te_trend[i],
                            "pred_anom": pred[i], "pred_yield": te_trend[i] + pred[i],
                        })
        print(f"  完成 {split_name}")
    return pd.DataFrame(rows)


def point_metrics(g):
    err = g["pred_anom"] - g["obs_anom"]
    mse, mse_trend = np.mean(err ** 2), np.mean(g["obs_anom"] ** 2)
    ye = g["pred_yield"] - g["obs_yield"]
    sst_y = np.sum((g["obs_yield"] - g["obs_yield"].mean()) ** 2)
    r = np.corrcoef(g["pred_anom"], g["obs_anom"])[0, 1] if g["pred_anom"].std() > 0 else np.nan
    return {
        "n": len(g),
        "msess": 1 - mse / mse_trend,              # 相对趋势基线的技能分数：>0 表示比只用趋势好
        "rmse_anom": np.sqrt(mse),
        "rmse_trend_only": np.sqrt(mse_trend),
        "r_anom": r,
        "rmse_yield": np.sqrt(np.mean(ye ** 2)),
        "rrmse_pct": 100 * np.sqrt(np.mean(ye ** 2)) / g["obs_yield"].mean(),
        "r2_yield": 1 - np.sum(ye ** 2) / sst_y if sst_y > 0 else np.nan,   # 含趋势，会高估技能，仅供参考
        # 距平上的 R²：以观测距平的均值为基准，不含趋势
        "r2_anom": 1 - mse * len(g) / np.sum((g["obs_anom"] - g["obs_anom"].mean()) ** 2),
    }


def year_sums(g, years):
    """每个年份的误差平方和与距平平方和，用于快速 bootstrap。"""
    s = g.assign(sse=(g["pred_anom"] - g["obs_anom"]) ** 2, sst=g["obs_anom"] ** 2) \
         .groupby("year")[["sse", "sst"]].sum().reindex(years).fillna(0.0)
    return s["sse"].to_numpy(), s["sst"].to_numpy()


def summarize(pred, B, seed, comparisons=True):
    rng = np.random.default_rng(seed)
    years = np.sort(pred["year"].unique())
    idx = rng.integers(0, len(years), size=(B, len(years)))   # 所有组合共用同一组年份抽样，便于配对比较

    skill_rows, boot = [], {}
    for (cutoff, fs, m), g in pred.groupby(["cutoff", "feature_set", "model"]):
        row = {"cutoff": cutoff, "feature_set": fs, "model": m, **point_metrics(g)}
        sse, sst = year_sums(g, years)
        bs = 1 - sse[idx].sum(1) / sst[idx].sum(1)
        boot[(cutoff, fs, m)] = bs
        row["msess_lo"], row["msess_hi"] = np.percentile(bs, [2.5, 97.5])
        skill_rows.append(row)
    skill = pd.DataFrame(skill_rows)

    gain = None
    if comparisons:
        gain_rows = []
        for cutoff in CUTOFF_MONTHS:
            for m in pred["model"].unique():
                for name, new, ref in COMPARISONS:
                    if (cutoff, new, m) not in boot or (cutoff, ref, m) not in boot:
                        continue
                    d = boot[(cutoff, new, m)] - boot[(cutoff, ref, m)]
                    point = skill.query("cutoff==@cutoff and model==@m and feature_set==@new")["msess"].iloc[0] \
                        - skill.query("cutoff==@cutoff and model==@m and feature_set==@ref")["msess"].iloc[0]
                    gain_rows.append({"cutoff": cutoff, "model": m, "comparison": name,
                                      "delta_msess": point,
                                      "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                                      "p_gain_gt0": np.mean(d > 0)})
        gain = pd.DataFrame(gain_rows)
    return skill, gain


# =============================================================================
# 4. 机制分析（全样本，描述性）
# =============================================================================
def full_sample_anomalies(df, cols):
    d = df.copy()
    d["anom"] = d["yield_t_ha"] - trend_of(fit_trend(d), d)
    z, _ = zscore_within_oblast(d, d, cols)
    zd = pd.DataFrame(z, columns=cols, index=d.index)
    for c in ("oblast", "year", "anom"):
        zd[c] = d[c]
    return zd


def residualize(y, X):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def corr_ci(x, y, years, B, rng):
    r = np.corrcoef(x, y)[0, 1]
    uy = np.unique(years)
    pos = {yr: np.where(years == yr)[0] for yr in uy}
    bs = []
    for _ in range(B):
        take = np.concatenate([pos[yr] for yr in rng.choice(uy, len(uy), replace=True)])
        if np.std(x[take]) > 0 and np.std(y[take]) > 0:
            bs.append(np.corrcoef(x[take], y[take])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return r, lo, hi


def mechanism(df, B, seed):
    cols = [c for c in SNOW + SOIL if c in df.columns]
    z = full_sample_anomalies(df, cols)
    rng = np.random.default_rng(seed)
    yrs = z["year"].to_numpy()
    rows = []

    def add(label, x, y, scope="all"):
        r, lo, hi = corr_ci(np.asarray(x, float), np.asarray(y, float), yrs if scope == "all" else sub_years, B, rng)
        rows.append({"scope": scope, "relation": label, "r": r, "lo": lo, "hi": hi})

    pairs = [("swe_max_mm", "anom"), ("swe_mar_mm", "anom"), ("melt_doy", "anom"),
             ("sm2_apr", "anom"), ("sm3_apr", "anom"),
             ("swe_max_mm", "sm2_apr"), ("swe_max_mm", "sm3_apr"), ("swe_mar_mm", "sm3_apr")]
    for a, b in pairs:
        if a in z and b in z:
            add(f"{a} ~ {b}", z[a], z[b])

    if {"swe_max_mm", "sm2_apr", "sm3_apr"} <= set(z.columns):
        ctrl = z[["sm2_apr", "sm3_apr"]].to_numpy()
        add("swe_max_mm ~ anom | sm2_apr, sm3_apr (partial)",
            residualize(z["swe_max_mm"].to_numpy(), ctrl), residualize(z["anom"].to_numpy(), ctrl))

    for ob, g in z.groupby("oblast"):
        if "swe_max_mm" in g:
            sub_years = g["year"].to_numpy()
            add("swe_max_mm ~ anom", g["swe_max_mm"], g["anom"], scope=ob)
    return pd.DataFrame(rows), z


def importance_jun(df, seed):
    cols = [c for c in FEATURE_SETS["Base+Snow+Soil"]("Jun") if c in df.columns]
    z = full_sample_anomalies(df, cols)
    rf = make_models(seed)["RF"].fit(z[cols].to_numpy(), z["anom"].to_numpy())
    pi = permutation_importance(rf, z[cols].to_numpy(), z["anom"].to_numpy(), n_repeats=30, random_state=seed)
    return pd.DataFrame({"feature": cols, "importance": pi.importances_mean, "std": pi.importances_std}) \
             .sort_values("importance", ascending=False)


# =============================================================================
# 5. 图（配色：分类色按固定顺序取前几个槽位；文字用中性墨色）
# =============================================================================
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"Base": "#2a78d6", "Base+Snow": "#eb6834", "Base+Soil": "#1baf7a", "Base+Snow+Soil": "#eda100"}
CATEGORICAL3 = ["#2a78d6", "#eb6834", "#1baf7a"]   # 散点图最多 3 类，超过则改用单色
SINGLE = "#2a78d6"
OBS_GRAY = "#898781"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "axes.titleweight": "regular",
    })
    return plt


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


ABLATION_SERIES = {"RS only": "#e87ba4", "Weather only": "#008300", "Base": "#2a78d6"}


def fig_skill(skill, model, out, series=None, fname="fig_skill_by_cutoff.png", title=None):
    plt = _plt()
    series = series or SERIES
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cutoffs = list(CUTOFF_MONTHS)
    x = np.arange(len(cutoffs))
    offsets = np.linspace(-0.09, 0.09, len(series))
    ax.axhline(0, color=AXIS, linewidth=1)
    ends = [[0.0, "trend-only baseline"]]      # 基线标签和各条线的右端标签一起排布，避免压住数据
    for (fs, color), dx in zip(series.items(), offsets):
        s = skill.query("model==@model and feature_set==@fs").set_index("cutoff").reindex(cutoffs)
        ax.vlines(x + dx, s["msess_lo"], s["msess_hi"], color=color, linewidth=1, alpha=0.5)
        ax.plot(x + dx, s["msess"], color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=fs)
        ends.append([s["msess"].iloc[-1], fs])
    # 右端直接标注：按数值排序后拉开最小间距，避免文字重叠
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for yv, fs in ends:
        ax.text(x[-1] + 0.22, yv, fs, color=MUTED if fs == "trend-only baseline" else INK2, fontsize=8, va="center")
    ax.set_ylim(lo, max(hi, ends[-1][0] + gap / 2))
    ax.set_xticks(x, [f"end of {c}" for c in cutoffs])
    ax.set_xlim(-0.4, len(cutoffs) - 0.1 + 0.9)
    ax.set_ylabel("Skill vs. trend baseline (MSESS)")
    ax.set_title(title or f"Forecast skill by issue date and input set ({model}, leave-one-year-out)", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=len(series), fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), dpi=300)
    plt.close(fig)


def fig_gain(gain, model, out):
    plt = _plt()
    comps = ["Snow over Base", "Snow over Base+Soil"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    cutoffs = list(CUTOFF_MONTHS)
    for ax, comp in zip(axes, comps):
        g = gain.query("model==@model and comparison==@comp").set_index("cutoff").reindex(cutoffs)
        x = np.arange(len(cutoffs))
        ax.bar(x, g["delta_msess"], width=0.55, color=SINGLE, edgecolor=SURFACE, linewidth=2)
        ax.vlines(x, g["lo"], g["hi"], color=INK2, linewidth=1)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(x, cutoffs)
        ax.set_title(comp, loc="left", color=INK)
        _style(ax)
    axes[0].set_ylabel("Δ skill (MSESS), 95% CI")
    fig.suptitle(f"Added value of winter snow ({model})", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_snow_gain.png"), dpi=300)
    plt.close(fig)


def fig_mechanism(z, out):
    plt = _plt()
    if not {"swe_max_mm", "sm2_apr"} <= set(z.columns):
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3))
    obl = sorted(z["oblast"].unique())
    colors = dict(zip(obl, CATEGORICAL3)) if len(obl) <= 3 else {o: SINGLE for o in obl}
    panels = [("swe_max_mm", "anom", "Peak SWE (z)", "Yield anomaly (t/ha)", "a  Snow vs. yield anomaly"),
              ("swe_max_mm", "sm2_apr", "Peak SWE (z)", "April soil moisture 7–28 cm (z)", "b  Snow vs. spring soil moisture")]
    for ax, (xc, yc, xl, yl, title) in zip(axes, panels):
        for o in obl:
            g = z[z["oblast"] == o]
            ax.scatter(g[xc], g[yc], s=22, color=colors[o], edgecolor=SURFACE, linewidth=1, label=o if len(obl) <= 3 else None)
        b1, b0 = np.polyfit(z[xc], z[yc], 1)
        xs = np.linspace(z[xc].min(), z[xc].max(), 50)
        ax.plot(xs, b1 * xs + b0, color=INK2, linewidth=1)
        r = np.corrcoef(z[xc], z[yc])[0, 1]
        ax.text(0.02, 0.96, f"r = {r:.2f}", transform=ax.transAxes, va="top", color=INK2, fontsize=8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left", color=INK)
        _style(ax)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    if len(obl) <= 3:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(obl), fontsize=8)
    fig.savefig(os.path.join(out, "fig_mechanism.png"), dpi=300)
    plt.close(fig)


def fig_importance(imp, out, top=15):
    plt = _plt()
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.25 * len(d) + 1.0))
    y = np.arange(len(d))
    ax.barh(y, d["importance"], height=0.6, color=SINGLE, edgecolor=SURFACE, linewidth=2)
    ax.hlines(y, d["importance"] - d["std"], d["importance"] + d["std"], color=INK2, linewidth=1)
    ax.set_yticks(y, d["feature"])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Permutation importance (increase in MSE)")
    ax.set_title("Top inputs, end-of-June forecast (RF, all inputs)", loc="left", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_importance.png"), dpi=300)
    plt.close(fig)


def fig_cases(cases, out):
    plt = _plt()
    if cases.empty:
        return
    agg = cases.groupby(["year", "feature_set"])[["obs_anom", "pred_anom"]].mean().reset_index()
    years = sorted(agg["year"].unique())
    obs = agg.groupby("year")["obs_anom"].first().reindex(years)
    series = [("Observed", obs.to_numpy(), OBS_GRAY)]
    for fs in ["Base", "Base+Snow+Soil"]:
        v = agg[agg["feature_set"] == fs].set_index("year")["pred_anom"].reindex(years).to_numpy()
        series.append((f"Predicted: {fs}", v, SERIES[fs]))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(years))
    w = 0.26
    for k, (lab, v, c) in enumerate(series):
        ax.bar(x + (k - 1) * w, v, width=w, color=c, edgecolor=SURFACE, linewidth=2, label=lab)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(x, [str(y) for y in years])
    ax.set_ylabel("Yield anomaly (t/ha), mean of oblasts")
    ax.set_title("Drought years: observed vs. end-of-June forecasts", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_case_years.png"), dpi=300)
    plt.close(fig)


# =============================================================================
# 6. 主流程
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--yields", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--oblasts", default=",".join(STUDY_OBLASTS), help="逗号分隔的 GAUL 州名")
    ap.add_argument("--models", default="Ridge,RF,GBM")
    ap.add_argument("--plot-model", default="Mean", help="画图用哪个模型（Mean = 三模型平均）")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--holdout-from", type=int, default=2020)
    ap.add_argument("--case-years", default="2010,2012,2021")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--era5-only", action="store_true", help="不用 NDVI / MODIS（长序列检验）")
    ap.add_argument("--start-year", type=int, default=None, help="只用该年份及以后的数据")
    ap.add_argument("--cutoffs", default=None, help="只算这些预报时点，逗号分隔，如 Apr,May")
    ap.add_argument("--no-extras", action="store_true", help="跳过外推检验、机制分析和图")
    a = ap.parse_args()
    global ERA5_ONLY, CUTOFF_MONTHS
    ERA5_ONLY = a.era5_only
    if a.cutoffs:
        CUTOFF_MONTHS = {k: v for k, v in CUTOFF_MONTHS.items() if k in a.cutoffs.split(",")}

    os.makedirs(a.out, exist_ok=True)
    oblasts = [s.strip() for s in a.oblasts.split(",") if s.strip()]
    models = [s.strip() for s in a.models.split(",") if s.strip()]
    df = load_data(a.features, a.yields, oblasts)
    if a.start_year:
        df = df[df["year"] >= a.start_year].reset_index(drop=True)
        print(f"只用 {a.start_year} 年及以后：{len(df)} 行")

    # --- 逐年留一：一次拿掉一整年（所有州），只用其余年份训练 ---
    print("逐年留一交叉验证 …")
    loyo = [(f"LOYO-{yr}", (df["year"] != yr).to_numpy()) for yr in sorted(df["year"].unique())]
    pred = run_splits(df, loyo, models, a.seed)
    pred.to_csv(os.path.join(a.out, "predictions_loyo.csv"), index=False)
    skill, gain = summarize(pred, a.bootstrap, a.seed)
    skill.to_csv(os.path.join(a.out, "skill_loyo.csv"), index=False)
    gain.to_csv(os.path.join(a.out, "gain_loyo.csv"), index=False)

    if a.no_extras:
        print(skill.query("model=='Mean'").pivot(index="feature_set", columns="cutoff", values="msess")
              .reindex(columns=list(CUTOFF_MONTHS)).round(3))
        print(gain.query("model=='Mean'")[["comparison", "cutoff", "delta_msess", "lo", "hi"]].round(3).to_string(index=False))
        return

    # --- 时间外推：用较早年份训练，预测最近几年 ---
    hold_mask = (df["year"] < a.holdout_from).to_numpy()
    if hold_mask.any() and (~hold_mask).any():
        print(f"时间外推检验（训练 < {a.holdout_from}，测试 ≥ {a.holdout_from}）…")
        hp = run_splits(df, [(f"holdout-{a.holdout_from}", hold_mask)], models, a.seed)
        hskill, _ = summarize(hp, a.bootstrap, a.seed, comparisons=False)
        hskill.to_csv(os.path.join(a.out, "skill_holdout.csv"), index=False)

    # --- 机制、重要性、个案年份 ---
    corr, z = mechanism(df, a.bootstrap, a.seed)
    corr.to_csv(os.path.join(a.out, "correlations.csv"), index=False)
    imp = importance_jun(df, a.seed)
    imp.to_csv(os.path.join(a.out, "importance_jun.csv"), index=False)
    case_years = [int(s) for s in a.case_years.split(",") if s.strip()]
    plot_model = a.plot_model if a.plot_model in models + ["Mean"] else models[0]
    cases = pred.query("cutoff=='Jun' and model==@plot_model and year in @case_years "
                       "and feature_set in ['Base','Base+Snow+Soil']")
    cases.to_csv(os.path.join(a.out, "case_years.csv"), index=False)

    # --- 图 ---
    fig_skill(skill, plot_model, a.out)
    fig_skill(skill, plot_model, a.out, series=ABLATION_SERIES, fname="fig_ablation_rs_weather.png",
              title=f"Remote sensing vs. weather inputs ({plot_model}, leave-one-year-out)")
    fig_gain(gain, plot_model, a.out)
    fig_mechanism(z, a.out)
    fig_importance(imp, a.out)
    fig_cases(cases, a.out)

    # --- 控制台摘要 ---
    pd.set_option("display.width", 140)
    print(f"\n相对趋势基线的技能分数 MSESS（{plot_model}，逐年留一；>0 表示优于只用趋势）")
    print(skill.query("model==@plot_model").pivot(index="feature_set", columns="cutoff", values="msess")
          .reindex(columns=list(CUTOFF_MONTHS)).round(3))
    print("\n加入积雪带来的技能提升（95% CI）")
    print(gain.query("model==@plot_model and comparison in ['Snow over Base','Snow over Base+Soil']")
          [["comparison", "cutoff", "delta_msess", "lo", "hi", "p_gain_gt0"]].round(3).to_string(index=False))
    print(f"\n结果已写入：{os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
