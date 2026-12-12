#!/usr/bin/env python3
"""
从 USDA《World Agricultural Production》月报 PDF 中提取哈萨克斯坦小麦单产预测（当年作物）。

输入：raw/usda_wap/<下一期发布日期>/production.pdf（内容是每年 4–8 月的报告，见 report_month）
输出：usda_kz_wheat_forecasts.csv
      列：release_date, harvest_year, release_month, area_mha, yield_t_ha, prod_mmt, check_ok, raw_row

做法：在"Wheat Area, Yield, and Production"表所在页，用文字坐标还原哈萨克斯坦这一行，
      行内依次是 面积 / 单产 / 产量 三组数（每组 3 或 4 个：前两年、上月预测、本月预测），
      取每组最后一个数作为当月对当年作物的预测；并用 面积 × 单产 ≈ 产量 做校验。
"""
import glob
import os
import re

import pandas as pd
from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))


def page_items(page):
    items = []

    def visit(text, cm, tm, font, size):
        t = text.strip()
        if t:
            items.append((round(tm[5] * cm[3] + cm[5], 1), tm[4] * cm[0] + cm[4], t))

    page.extract_text(visitor_text=visit)
    return items


def kz_row(path):
    reader = PdfReader(path)
    for page in reader.pages:
        txt = page.extract_text() or ""
        m = re.search(r"(\S+)\s+Area,\s*Yield", txt)
        if not m or not m.group(1).lower().startswith("wheat"):
            continue
        items = page_items(page)
        kz = [it for it in items if re.search(r"Kazak", it[2])]
        if not kz:
            continue
        y0 = kz[0][0]
        row = sorted([it for it in items if abs(it[0] - y0) < 2.5], key=lambda it: it[1])
        return " ".join(it[2] for it in row)
    return None


def report_month(path, folder_month):
    """报告实际所属月份。注意：raw/usda_wap/ 的文件夹日期是下一期的发布日期，
    PDF 内容其实是上个月的报告（例如 2013-06-12 文件夹里是 2013 年 5 月报告，
    页面编号 WAP 5-13）。优先读 PDF 里的 "WAP m-yy" 编号，读不到时用文件夹月份减 1。"""
    try:
        reader = PdfReader(path)
        txt = " ".join((p.extract_text() or "") for p in reader.pages[:3])
        m = re.search(r"WAP\s*(\d{1,2})\s*-\s*\d{2}", txt)
        if m:
            return int(m.group(1))
        months = ["January", "February", "March", "April", "May", "June", "July", "August", "September"]
        m = re.search(r"(" + "|".join(months) + r")\s+\d{4}", txt)
        if m:
            return months.index(m.group(1)) + 1
    except Exception:
        pass
    return folder_month - 1


def ok(area, yld, prod):
    return prod > 0 and abs(area * yld - prod) / prod < 0.06


def parse(row):
    """返回 (面积, 单产, 产量, 两年前单产, 一年前单产, 校验是否通过)。"""
    name = re.search(r"Kazak\w*", row)
    before, after = row[:name.start()], row[name.end():]
    nb = [float(x) for x in re.findall(r"-?\d+\.\d{2}", before)]
    na = [float(x) for x in re.findall(r"-?\d+\.\d{2}", after)]
    # 新格式（约 2006 年起）：整行是一个文本块，顺序为
    # [两年前面积] 国家名 [年变化% 年变化 月变化% 月变化 本月产量 一年前面积 上月面积 本月面积
    #  两年前单产 一年前单产 上月单产 本月单产 两年前产量 一年前产量 上月产量]
    if len(nb) == 1 and len(na) >= 15:
        area, yld, prod = na[7], na[11], na[4]
        if ok(area, yld, prod):
            return area, yld, prod, na[8], na[9], True
    # 新格式的 6 月报告没有"上月"列：
    # [年变化% 年变化 本月产量 一年前面积 本月面积 两年前单产 一年前单产 本月单产 两年前产量 一年前产量]
    if len(nb) == 1 and len(na) == 10:
        area, yld, prod = na[4], na[7], na[2]
        if ok(area, yld, prod):
            return area, yld, prod, na[5], na[6], True
    if nb:
        return None, None, None, None, None, False
    # 旧格式（2002–2005）：国家名后依次是 面积 / 单产 / 产量 三组，每组 3 或 4 个
    for k in (4, 3):
        if len(na) >= 3 * k:
            area, yld, prod = na[k - 1], na[2 * k - 1], na[3 * k - 1]
            if ok(area, yld, prod):
                return area, yld, prod, na[k], na[k + 1], True
    return None, None, None, None, None, False


def main():
    rows = []
    for pdf in sorted(glob.glob(os.path.join(HERE, "raw", "usda_wap", "*", "production.pdf"))):
        date = os.path.basename(os.path.dirname(pdf))
        try:
            row = kz_row(pdf)
        except Exception as e:                         # 个别 PDF 解析失败时记录下来
            row = None
            print(date, "parse error:", e)
        area, yld, prod, y2, y1, good = parse(row) if row else (None,) * 5 + (False,)
        rep = report_month(pdf, int(date[5:7]))
        rows.append({"release_date": date, "harvest_year": int(date[:4]), "release_month": rep,
                     "folder_month": int(date[5:7]),
                     "area_mha": area, "yield_t_ha": yld, "prod_mmt": prod,
                     "yield_two_years_ago": y2, "yield_last_year": y1, "check_ok": good, "raw_row": row})
    df = pd.DataFrame(rows)
    # 4 月报告还没有新作物的预测，"本年"列是上一年的作物（例如 2012 年 4 月报告给出的 22.73 Mt
    # 是 2011 年产量），不能作为当年预测。5 月报告是 USDA 对新作物的第一次预测，可以用。
    df["usable_forecast"] = df["check_ok"] & (df["release_month"] >= 5)
    df.to_csv(os.path.join(HERE, "usda_kz_wheat_forecasts.csv"), index=False)
    print(f"{len(df)} 期报告，成功提取 {int(df['check_ok'].sum())} 期")
    print(df[df.usable_forecast].pivot_table(index="harvest_year", columns="release_month", values="yield_t_ha").round(2).to_string())


if __name__ == "__main__":
    main()
