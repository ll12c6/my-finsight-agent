"""
扩充语料：再生成 3 份不同公司、不同图表类型（折线图 / 饼图 / 柱状图+增速）的模拟研报 PDF。
同时把每张图的"标准答案"写入 data/ground_truth.json —— 第 4 关做评测时用它出题、判分。

运行： python scripts/generate_corpus.py
输出： data/reports/*.pdf   data/reports/charts/*.png   data/ground_truth.json
"""
import json
import math
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from generate_sample_report import get_font

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "data" / "reports"
CHART_DIR = REPORT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
FONT_FILE = "C:/Windows/Fonts/msyh.ttc" if Path("C:/Windows/Fonts/msyh.ttc").exists() else None
W, H = 960, 560
L, B, R, T = 90, 450, 900, 110


def new_canvas(title, subtitle):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 25), title, fill="#1a1a1a", font=get_font(22))
    d.text((40, 58), subtitle, fill="#666666", font=get_font(14))
    return img, d


def axes(d, max_val, step):
    d.line([(L, T), (L, B)], fill="#333", width=2)
    d.line([(L, B), (R, B)], fill="#333", width=2)
    for v in range(0, int(max_val) + 1, step):
        y = B - int(v / max_val * (B - T))
        d.line([(L, y), (R, y)], fill="#e5e7eb")
        d.text((L - 48, y - 10), str(v), fill="#555", font=get_font(14))


# ---------- 折线图：云景新能源 ----------
def chart_line():
    years = ["2021A", "2022A", "2023A", "2024A", "2025E"]
    series = {"动力电池出货量": [48, 82, 110, 135, 168], "储能电池出货量": [9, 22, 41, 76, 118]}
    colors = {"动力电池出货量": "#2563eb", "储能电池出货量": "#16a34a"}
    img, d = new_canvas("图表 2：2021-2025E 云景新能源电池出货量", "单位：GWh | 数据来源：公司公告、行业协会")
    axes(d, 180, 30)
    gap = (R - L) // len(years)
    xs = [L + gap * i + gap // 2 for i in range(len(years))]
    for name, vals in series.items():
        pts = [(x, B - int(v / 180 * (B - T))) for x, v in zip(xs, vals)]
        d.line(pts, fill=colors[name], width=3)
        for (x, y), v in zip(pts, vals):
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=colors[name])
            d.text((x - 12, y - 26), str(v), fill=colors[name], font=get_font(14))
    for x, yr in zip(xs, years):
        d.text((x - 25, B + 12), yr, fill="#111", font=get_font(15))
    d.rectangle([560, 30, 582, 46], fill=colors["动力电池出货量"]); d.text((590, 28), "动力电池出货量", fill="#333", font=get_font(14))
    d.rectangle([730, 30, 752, 46], fill=colors["储能电池出货量"]); d.text((760, 28), "储能电池出货量", fill="#333", font=get_font(14))
    d.text((40, 522), "注：2025E 为机构预测值；储能电池出货量2022-2025E的年均复合增速显著高于动力电池。", fill="#4b5563", font=get_font(14))
    path = CHART_DIR / "yunjing_shipment_line.png"
    img.save(path)
    truth = {"chart_type": "折线图", "unit": "GWh", "categories": years,
             "series": {k: dict(zip(years, v)) for k, v in series.items()}}
    return path, truth


# ---------- 饼图：澜海生物 ----------
def chart_pie():
    items = [("创新药", 52), ("仿制药", 28), ("CXO服务", 14), ("其他", 6)]
    colors = ["#2563eb", "#f59e0b", "#16a34a", "#9ca3af"]
    img, d = new_canvas("图表 3：2024年澜海生物营业收入结构", "2024A 总营收 86.0 亿元 | 单位：占总营收比例 %")
    box = [120, 110, 440, 430]
    start = -90.0
    for (name, pct), c in zip(items, colors):
        end = start + pct * 3.6
        d.pieslice(box, start, end, fill=c, outline="white")
        start = end
    for i, ((name, pct), c) in enumerate(zip(items, colors)):
        y = 170 + i * 55
        d.rectangle([560, y, 590, y + 24], fill=c)
        d.text((605, y), f"{name}：{pct}%", fill="#222", font=get_font(20))
    d.text((40, 522), "注：创新药收入同比增长41%，其中核心单品 LH-201 贡献创新药收入的68%。", fill="#4b5563", font=get_font(14))
    path = CHART_DIR / "lanhai_revenue_pie.png"
    img.save(path)
    truth = {"chart_type": "饼图", "unit": "占总营收%", "total_revenue_2024_yi": 86.0,
             "series": {"2024营收结构": {n: p for n, p in items}}}
    return path, truth


# ---------- 柱状图 + 同比增速：星河云 ----------
def chart_bar_growth():
    qs = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    rev = [18.2, 21.5, 25.9, 31.4]
    yoy = ["+12.0%", "+18.5%", "+24.3%", "+33.1%"]
    img, d = new_canvas("图表 4：2024年星河云分季度营收及同比增速", "单位：亿元人民币 | 括号为同比增速")
    axes(d, 40, 10)
    gap = (R - L) // 4
    for i, (q, v, g) in enumerate(zip(qs, rev, yoy)):
        cx = L + gap * i + gap // 2
        h = int(v / 40 * (B - T))
        d.rectangle([cx - 40, B - h, cx + 40, B], fill="#7c3aed")
        d.text((cx - 22, B - h - 26), f"{v}", fill="#5b21b6", font=get_font(15))
        d.text((cx - 28, B + 12), q, fill="#111", font=get_font(15))
        d.text((cx - 30, B + 36), f"({g})", fill="#dc2626", font=get_font(14))
    d.text((40, 522), "注：2024Q4 营收创单季历史新高，AI 云服务占比提升至 47%。", fill="#4b5563", font=get_font(14))
    path = CHART_DIR / "xinghe_quarter_bar.png"
    img.save(path)
    truth = {"chart_type": "柱状图", "unit": "亿元",
             "series": {"季度营收": dict(zip(qs, rev)), "同比增速": dict(zip(qs, yoy))}}
    return path, truth


REPORTS = [
    {
        "file": "yunjing_report.pdf", "company": "云景新能源", "chart": chart_line,
        "title": "云景新能源 (300888.SZ) 2024年度深度研报",
        "sections": [
            "一、核心逻辑：储能业务进入高速放量期\n公司储能电池出货规模持续扩张，动力与储能双轮驱动格局已经形成。\n具体出货量及两条业务线的增长对比请参见下方【图表 2】。",
            "二、盈利与现金流\n2024年公司经营性现金流净额为32.4亿元，资本开支同比下降12%，财务结构稳健。",
            "三、风险提示\n1. 上游碳酸锂价格大幅波动；2. 海外贸易政策变化；3. 行业产能阶段性过剩。",
        ],
    },
    {
        "file": "lanhai_report.pdf", "company": "澜海生物", "chart": chart_pie,
        "title": "澜海生物 (688777.SH) 2024年度深度研报",
        "sections": [
            "一、核心逻辑：创新药占比持续提升\n公司正由仿制药企业向创新药企业转型，收入结构显著优化。\n2024年营业收入结构详见下方【图表 3】。",
            "二、研发管线\n公司2024年研发投入为14.2亿元，目前共有9个临床阶段在研管线，其中3个已进入III期。",
            "三、风险提示\n1. 核心单品集采降价风险；2. 临床试验失败风险；3. 医保谈判结果不及预期。",
        ],
    },
    {
        "file": "xinghe_report.pdf", "company": "星河云", "chart": chart_bar_growth,
        "title": "星河云 (002666.SZ) 2024年度深度研报",
        "sections": [
            "一、核心逻辑：AI 云服务驱动营收加速\n公司2024年各季度营收逐季提升，增速持续走高。\n分季度营收及同比增速详见下方【图表 4】。",
            "二、成本与费用\n2024年公司销售费用率为9.8%，较上年下降1.6个百分点，规模效应逐步显现。",
            "三、风险提示\n1. 云计算价格战加剧；2. 大客户集中度较高；3. 算力资源采购成本上升。",
        ],
    },
]


def build_pdf(spec, chart_path):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    kw = dict(fontsize=11, fontname="china-ss", fontfile=FONT_FILE)
    page.insert_textbox(pymupdf.Rect(45, 40, 550, 80), spec["title"], fontsize=14, fontname="china-ss", fontfile=FONT_FILE)
    page.insert_textbox(pymupdf.Rect(45, 85, 550, 265), spec["sections"][0] + "\n\n" + spec["sections"][1], **kw)
    page.insert_image(pymupdf.Rect(45, 275, 550, 570), filename=str(chart_path))
    page.insert_textbox(pymupdf.Rect(45, 585, 550, 700), spec["sections"][2], **kw)
    out = REPORT_DIR / spec["file"]
    doc.save(out)
    doc.close()
    return out


if __name__ == "__main__":
    truth_all = {}
    for spec in REPORTS:
        chart_path, truth = spec["chart"]()
        pdf = build_pdf(spec, chart_path)
        truth.update({"company": spec["company"], "chart_png": chart_path.relative_to(ROOT).as_posix(), "pdf": pdf.relative_to(ROOT).as_posix()})
        truth_all[spec["file"]] = truth
        print("[OK]", pdf.name)
    (ROOT / "data" / "ground_truth.json").write_text(json.dumps(truth_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] ground_truth.json 已写入")
