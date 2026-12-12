#!/usr/bin/env python3
"""
积雪 → 春季土壤水这一环节的独立检验（回应“循环论证”意见）。

ERA5-Land 的土壤水由同一个陆面模式根据 ERA5-Land 的融雪算出，所以“积雪—土壤水”相关部分只是在验证模式本身。
这里改用 SMAP L4（NASA，9 km，2015 年起；同化 SMAP 卫星亮温，驱动数据和陆面模式都和 ERA5-Land 无关）
的 4 月土壤水，看峰值雪水当量和它的关系是否仍然成立。

输入：data/gee_export/kz_oblast_smap_2015_2025.csv（gee/kz_wheat_features_v2.js 导出）
      data/gee_export/kz_oblast_features_v2_2001_2025.csv、data/kz_wheat_yield_oblast.csv
输出：results/smap_check.csv
做法：各变量在州内标准化（和主分析一致），产量取州内线性趋势的距平；相关系数的 95% 置信区间按年份 bootstrap。
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "data", "gee_export")
NAME = {"Akmola": "Akmolinskaya", "Kostanay": "Kustanayskaya", "North Kazakhstan": "Severo-kazachstanskaya"}


def main(B=2000, seed=42):
    f = pd.read_csv(os.path.join(G, "kz_oblast_features_v2_2001_2025.csv"))
    s = pd.read_csv(os.path.join(G, "kz_oblast_smap_2015_2025.csv"))
    y = pd.read_csv(os.path.join(ROOT, "data", "kz_wheat_yield_oblast.csv"))
    y["ADM1_NAME"] = y["oblast"].map(NAME)
    y = y[(y.year >= 2001) & y.ADM1_NAME.notna()].copy()
    # 产量距平：2001–2025 年每州线性趋势（和主分析的全样本描述性分析一致）
    y["anom"] = y.groupby("ADM1_NAME", group_keys=False).apply(
        lambda g: g.yield_t_ha - np.polyval(np.polyfit(g.year, g.yield_t_ha, 1), g.year))
    d = s.merge(f, on=["ADM1_NAME", "year"]).merge(y[["ADM1_NAME", "year", "anom"]], on=["ADM1_NAME", "year"])
    cols = ["swe_max_mm", "sm2_apr", "sm3_apr", "smap_root_apr", "smap_surf_apr", "anom"]
    z = d[["ADM1_NAME", "year"]].copy()
    for c in cols:
        z[c] = d.groupby("ADM1_NAME")[c].transform(lambda v: (v - v.mean()) / v.std(ddof=0))

    rng = np.random.default_rng(seed)
    years = z.year.unique()
    pos = {yr: np.where(z.year.to_numpy() == yr)[0] for yr in years}
    rows = []
    for a, b in [("swe_max_mm", "sm2_apr"), ("swe_max_mm", "sm3_apr"),
                 ("swe_max_mm", "smap_root_apr"), ("swe_max_mm", "smap_surf_apr"),
                 ("sm3_apr", "smap_root_apr"), ("sm2_apr", "smap_root_apr"),
                 ("smap_root_apr", "anom"), ("swe_max_mm", "anom")]:
        x, v = z[a].to_numpy(), z[b].to_numpy()
        bs = []
        for _ in range(B):
            t = np.concatenate([pos[yr] for yr in rng.choice(years, len(years))])
            if x[t].std() > 0 and v[t].std() > 0:
                bs.append(np.corrcoef(x[t], v[t])[0, 1])
        rows.append({"relation": f"{a} ~ {b}", "n": len(x), "years": f"{years.min()}–{years.max()}",
                     "r": np.corrcoef(x, v)[0, 1], "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "smap_check.csv"), index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
