#!/usr/bin/env python3
"""
把哈萨克斯坦国家统计局（stat.gov.kz）各州的动态表整理成建模用的小麦单产表。

输入（data/raw/ 下，原始文件不做修改）：
  stat_gov_kz_region_akmola_yield_grains/table.xls     阿克莫拉：谷物与小麦单产，全州 + 分区，1991–2025
  stat_gov_kz_region_kostanay_yield_grains/table.xls   科斯塔奈：谷物与小麦单产，全州 + 分区，1990–2025
  stat_gov_kz_region_sko_productivity/table.xls        北哈萨克斯坦：全州主要作物单产，1990–2025
  stat_gov_kz_region_sko_area_yield_harvest/table.xlsx 北哈萨克斯坦：分区面积、产量、单产，1990–2025

输出：
  kz_wheat_yield_oblast.csv    oblast, year, yield_t_ha, flag
  kz_wheat_yield_district.csv  oblast, district, year, yield_t_ha

单位：原表为公担/公顷（centner/ha），这里除以 10 换算成 t/ha。
用法：python build_yield_table.py
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")


def read(path, sheet=0):
    return pd.read_excel(os.path.join(RAW, path), sheet_name=sheet, header=None, dtype=str).fillna("")


def to_year(v):
    m = re.match(r"\s*((?:19|20)\d\d)", str(v))
    return int(m.group(1)) if m else None


def to_num(v):
    v = str(v).strip().replace(",", ".").replace(" ", "")
    try:
        return float(v)
    except ValueError:
        return np.nan            # "-"、空白等表示无数据


def wheat_block(df, marker):
    """找到第一列含 marker 的行，其后第一个年份表头行开始，读到空行为止。返回长表 name, year, value。"""
    start = next(i for i in range(len(df)) if re.search(marker, df.iloc[i, 0], re.I))

    def is_header(i):
        return sum(to_year(v) is not None for v in df.iloc[i, 1:]) >= 5

    # 块内若有自己的年份表头（在标记行之后 3 行内）就用它，否则沿用上方最近的表头
    below = [i for i in range(start, min(start + 4, len(df))) if is_header(i)]
    if below:
        hdr, first = below[0], below[0] + 1
    else:
        hdr, first = next(i for i in range(start, -1, -1) if is_header(i)), start + 1
    years = {j: to_year(df.iloc[hdr, j]) for j in range(1, df.shape[1]) if to_year(df.iloc[hdr, j])}
    rows = []
    for i in range(first, len(df)):
        name = df.iloc[i, 0].strip()
        if not name:
            break
        for j, yr in years.items():
            rows.append({"name": name, "year": yr, "value": to_num(df.iloc[i, j])})
    return pd.DataFrame(rows)


def main():
    out_obl, out_dist = [], []

    # ---- 阿克莫拉：小麦块，第一行为全州 ----
    ak = wheat_block(read("stat_gov_kz_region_akmola_yield_grains/table.xls"), r"пшениц")
    is_total = ak["name"].str.contains("Всего по области")
    out_obl.append(ak[is_total].assign(oblast="Akmola"))
    out_dist.append(ak[~is_total].assign(oblast="Akmola"))

    # ---- 科斯塔奈：小麦块，第一行为全州 ----
    ko = wheat_block(read("stat_gov_kz_region_kostanay_yield_grains/table.xls"), r"wheat")
    is_total = ko["name"].str.contains("Kostanay region", case=False)
    out_obl.append(ko[is_total].assign(oblast="Kostanay"))
    out_dist.append(ko[~is_total].assign(oblast="Kostanay"))

    # ---- 北哈萨克斯坦：全州用主要作物单产表的“小麦”列；分区用分区单产表的小麦块 ----
    sk = read("stat_gov_kz_region_sko_productivity/table.xls", "Productivity")
    col = next(j for j in range(sk.shape[1]) if re.search(r"wheat", sk.iloc[2, j], re.I))
    sko = pd.DataFrame([{"name": "North Kazakhstan", "year": to_year(sk.iloc[i, 0]), "value": to_num(sk.iloc[i, col])}
                        for i in range(3, len(sk)) if to_year(sk.iloc[i, 0])])
    out_obl.append(sko.assign(oblast="North Kazakhstan"))
    skd = wheat_block(read("stat_gov_kz_region_sko_area_yield_harvest/table.xlsx", "Hroductivity (district)"), r"we?at")
    skd = skd[~skd["name"].str.contains("region", case=False)]
    out_dist.append(skd.assign(oblast="North Kazakhstan"))

    obl = pd.concat(out_obl)
    obl = obl.assign(yield_t_ha=(obl["value"] / 10).round(3))[["oblast", "year", "yield_t_ha"]]
    obl["flag"] = np.where((obl["oblast"] == "Kostanay") & (obl["year"] == 2023),
                           "2023 revised (household data, see source note)", "")
    obl = obl.dropna(subset=["yield_t_ha"]).sort_values(["oblast", "year"])

    dist = pd.concat(out_dist).rename(columns={"name": "district"})
    dist = dist.assign(yield_t_ha=(dist["value"] / 10).round(3))[["oblast", "district", "year", "yield_t_ha"]]
    dist = dist.dropna(subset=["yield_t_ha"]).sort_values(["oblast", "district", "year"])

    obl.to_csv(os.path.join(HERE, "kz_wheat_yield_oblast.csv"), index=False)
    dist.to_csv(os.path.join(HERE, "kz_wheat_yield_district.csv"), index=False)

    print("州级：")
    print(obl.groupby("oblast")["year"].agg(["min", "max", "count"]))
    print(obl.pivot(index="year", columns="oblast", values="yield_t_ha").loc[2001:].round(2).to_string())
    print(f"\n分区级：{dist['district'].nunique()} 个区，{len(dist)} 行")
    print(dist.groupby("oblast")["district"].nunique())


if __name__ == "__main__":
    main()
