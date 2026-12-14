#!/usr/bin/env python3
"""
把本研究的季内预报和 USDA《World Agricultural Production》月报对哈萨克斯坦小麦单产的预测逐月对比。

对齐方式（USDA 报告在本研究预报时点之后约 10 天发布，信息截止日期大致相同）：
  本研究 4 月底（播种前） ↔ USDA 5 月报告（约 5 月 10 日发布，USDA 对新作物的第一次预测）
  本研究 5 月底 ↔ USDA 6 月报告
  本研究 6 月底 ↔ USDA 7 月报告
  本研究 7 月底 ↔ USDA 8 月报告
  本研究 8 月底 ↔ USDA 9 月报告（没有下载 9 月报告，这一行不比较）
注意：raw/usda_wap/ 文件夹日期比报告月份晚一个月，月份以 build_usda_forecasts.py 读出的 release_month 为准。
4 月报告还没有新作物预测，不使用。

比较口径（两者预测对象不同，所以各自对照自己的"真值"，比相对指标）：
  - USDA：哈萨克斯坦全国单产；真值取 USDA 两年后报告中的最终估计（没有时取次年报告的初步估计）
  - 本研究：北部三州按耕地面积加权的区域单产；真值为统计局官方单产按同样权重汇总
  指标：相对误差 rRMSE（%）、相对趋势基线的技能分数 MSESS（趋势逐年留一拟合）
  补充：把 USDA 的预测换算成相对其趋势的距平，和三州真实距平求相关，检验同一目标上的表现

用法：python usda_benchmark.py （在项目根目录运行）
"""
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
GAUL = {"Akmola": "Akmolinskaya", "Kostanay": "Kustanayskaya", "North Kazakhstan": "Severo-kazachstanskaya"}
MONTH_OF_CUTOFF = {"Apr": 5, "May": 6, "Jun": 7, "Jul": 8, "Aug": 9}
MODEL = "Mean"                                   # 事先规定：三个模型的平均
FSET = {}                                        # 所有时点（含 4 月底）都用 Base，与表 II 一致
B, SEED = 2000, 42


def usda_truth(usda):
    """每个作物年份 Y 的 USDA 最终估计：优先取 Y+2 年最新一期（6–9 月）报告中的"两年前单产"，
    没有时取 Y+1 年最新一期报告中的"一年前单产"（初步估计）。"""
    truth = {}
    late = usda.sort_values("release_date").groupby("harvest_year").last()
    for y in sorted(usda.harvest_year.unique()):
        if y + 2 in late.index and pd.notna(late.loc[y + 2, "yield_two_years_ago"]):
            truth[y] = (late.loc[y + 2, "yield_two_years_ago"], "final (Y+2 report)")
        elif y + 1 in late.index and pd.notna(late.loc[y + 1, "yield_last_year"]):
            truth[y] = (late.loc[y + 1, "yield_last_year"], "prelim (Y+1 report)")
    return truth


def loyo_trend(years, values):
    years, values = np.asarray(years, float), np.asarray(values, float)
    out = np.empty_like(values)
    for i in range(len(years)):
        m = np.arange(len(years)) != i
        b1, b0 = np.polyfit(years[m], values[m], 1)
        out[i] = b1 * years[i] + b0
    return out


def scores(obs, pred, trend):
    e, et = pred - obs, trend - obs
    return {"n": len(obs), "rrmse_pct": 100 * np.sqrt(np.mean(e ** 2)) / np.mean(obs),
            "msess_vs_trend": 1 - np.mean(e ** 2) / np.mean(et ** 2),
            "rrmse_trend_pct": 100 * np.sqrt(np.mean(et ** 2)) / np.mean(obs)}


def main():
    usda_all = pd.read_csv(os.path.join(ROOT, "data", "usda_kz_wheat_forecasts.csv"))
    usda = usda_all[usda_all.usable_forecast]
    truth = usda_truth(usda)

    # ---- 本研究：三州加权 ----
    w = pd.read_csv(os.path.join(ROOT, "data", "gee_export", "kz_oblast_crop_area_copernicus.csv")).set_index("ADM1_NAME")["sum"]
    pred_all = pd.read_csv(os.path.join(RES, "predictions_loyo.csv"))
    pred_all = pred_all[pred_all.model == MODEL]
    pred = pd.concat([pred_all[(pred_all.cutoff == c) & (pred_all.feature_set == FSET.get(c, "Base"))]
                      for c in MONTH_OF_CUTOFF]).copy()
    pred["w"] = pred["oblast"].map(w)
    agg = pred.groupby(["cutoff", "year"]).apply(
        lambda g: pd.Series({"obs": np.average(g.obs_yield, weights=g.w), "pred": np.average(g.pred_yield, weights=g.w)}),
        include_groups=False).reset_index()

    rng = np.random.default_rng(SEED)
    rows, detail = [], []
    for cutoff, month in MONTH_OF_CUTOFF.items():
        u = usda[usda.release_month == month].set_index("harvest_year")["yield_t_ha"]
        ours = agg[agg.cutoff == cutoff].set_index("year")
        common = [y for y in sorted(truth) if y in u.index and y in ours.index]
        if len(common) < 5:
            print(f"end of {cutoff}: USDA {month} 月报告不足（{len(common)} 年），跳过")
            continue
        ut = np.array([truth[y][0] for y in common])
        up = u.loc[common].to_numpy()
        ot, op = ours.loc[common, "obs"].to_numpy(), ours.loc[common, "pred"].to_numpy()
        tu, to = loyo_trend(common, ut), loyo_trend(common, ot)       # 两条序列各自的趋势，都是逐年留一拟合
        s_u, s_o = scores(ut, up, tu), scores(ot, op, to)
        u_anom, o_true_anom, o_pred_anom = up - tu, ot - to, op - to

        # 按年份配对 bootstrap：同一组抽样年份上同时计算两边的指标，得到差值的置信区间
        n = len(common)
        idx = rng.integers(0, n, size=(B, n))
        def boot(obs, prd, trd):
            e2, t2 = (prd - obs) ** 2, (trd - obs) ** 2
            rr = 100 * np.sqrt(e2[idx].mean(1)) / obs[idx].mean(1)
            ms = 1 - e2[idx].sum(1) / t2[idx].sum(1)
            return rr, ms
        rr_o, ms_o = boot(ot, op, to)
        rr_u, ms_u = boot(ut, up, tu)
        d_rr, d_ms = rr_o - rr_u, ms_o - ms_u
        r_o_bs = [np.corrcoef(o_pred_anom[i], o_true_anom[i])[0, 1] for i in idx[:1000]]
        r_u_bs = [np.corrcoef(u_anom[i], o_true_anom[i])[0, 1] for i in idx[:1000] if np.std(u_anom[i]) > 0]
        rows.append({"our_issue": f"end of {cutoff}", "our_features": FSET.get(cutoff, "Base"),
                     "usda_release": f"{month:02d}", "years": f"{common[0]}–{common[-1]}", "n": n,
                     "usda_rrmse_pct": s_u["rrmse_pct"], "usda_msess": s_u["msess_vs_trend"],
                     "ours_rrmse_pct": s_o["rrmse_pct"], "ours_msess": s_o["msess_vs_trend"],
                     "trend_rrmse_usda_pct": s_u["rrmse_trend_pct"], "trend_rrmse_ours_pct": s_o["rrmse_trend_pct"],
                     "d_rrmse_pp": s_o["rrmse_pct"] - s_u["rrmse_pct"],
                     "d_rrmse_lo": np.percentile(d_rr, 2.5), "d_rrmse_hi": np.percentile(d_rr, 97.5),
                     "d_msess": s_o["msess_vs_trend"] - s_u["msess_vs_trend"],
                     "d_msess_lo": np.percentile(d_ms, 2.5), "d_msess_hi": np.percentile(d_ms, 97.5),
                     "frac_ours_better_msess": np.mean(d_ms > 0),
                     "r_usda_anom_vs_3oblast": np.corrcoef(u_anom, o_true_anom)[0, 1],
                     "r_usda_lo": np.percentile(r_u_bs, 2.5), "r_usda_hi": np.percentile(r_u_bs, 97.5),
                     "r_ours_anom_vs_3oblast": np.corrcoef(o_pred_anom, o_true_anom)[0, 1],
                     "r_ours_lo": np.percentile(r_o_bs, 2.5), "r_ours_hi": np.percentile(r_o_bs, 97.5),
                     # USDA 预测距平的离散程度：接近 0 说明预报基本就是趋势外推
                     "sd_usda_anom": np.std(u_anom), "sd_true_anom_usda": np.std(ut - tu),
                     "sd_ours_pred_anom": np.std(o_pred_anom), "sd_true_anom_ours": np.std(o_true_anom)})
        for y, a, b, c, d in zip(common, ut, up, ot, op):
            detail.append({"year": y, "our_issue": cutoff, "usda_release_month": month, "usda_truth": a,
                           "truth_source": truth[y][1], "usda_forecast": b,
                           "ours_truth_3oblast": c, "ours_forecast_3oblast": d})

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RES, "usda_benchmark.csv"), index=False)
    pd.DataFrame(detail).to_csv(os.path.join(RES, "usda_benchmark_by_year.csv"), index=False)
    pd.DataFrame([{"year": y, "usda_truth": v[0], "truth_source": v[1]} for y, v in truth.items()]) \
      .to_csv(os.path.join(RES, "usda_truth.csv"), index=False)
    counts = usda_all.groupby("release_month").agg(reports=("check_ok", "size"), parsed=("check_ok", "sum"),
                                                   usable=("usable_forecast", "sum"))
    counts.to_csv(os.path.join(RES, "usda_report_counts.csv"))
    pd.set_option("display.width", 200)
    print(counts)
    print(res.round(3).T.to_string())
    fig(res)


def fig(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    x = np.arange(len(res))
    labels = [f"{r.our_issue[7:]}→{int(r.usda_release)}" for r in res.itertuples()]
    for ax, (col_o, col_u, title, ylab) in zip(axes, [
            ("ours_rrmse_pct", "usda_rrmse_pct", "a  Relative error", "rRMSE (%)"),
            ("ours_msess", "usda_msess", "b  Skill vs. trend", "MSESS")]):
        ax.bar(x - 0.18, res[col_o], width=0.34, color="#2a78d6", edgecolor=SURFACE, linewidth=2, label="This study (3 oblasts)")
        ax.bar(x + 0.18, res[col_u], width=0.34, color="#eb6834", edgecolor=SURFACE, linewidth=2, label="USDA WAP (national)")
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(x, labels)
        ax.set_title(title, loc="left", color=INK)
        ax.set_ylabel(ylab)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_xlabel("our issue date → USDA release", color=INK2)
    axes[1].set_xlabel("our issue date → USDA release", color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8)
    fig.savefig(os.path.join(RES, "fig_usda_benchmark.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
