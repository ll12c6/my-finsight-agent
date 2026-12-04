"""
生成用于测试的模拟半导体与AI算力行业研报图表（纯 Pillow + PyMuPDF 绘制，无需额外依赖）
运行后会生成：
1. data/charts/ai_revenue_chart.png （一张包含2022-2025E三大云厂商AI资本开支与营收对比的双轴/分组柱状图）
2. data/sample_tech_report.pdf （一份包含文字分析、财务表格和上述图表的2页模拟深度研报 PDF）
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import fitz  # PyMuPDF

ROOT_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = ROOT_DIR / "data" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def get_font(size: int):
    # 优先使用 Windows 自带的微软雅黑或黑体，保证中文清晰显示
    for font_path in [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


def create_sample_chart() -> Path:
    img_w, img_h = 960, 560
    img = Image.new("RGB", (img_w, img_h), "white")
    draw = ImageDraw.Draw(img)

    font_title = get_font(22)
    font_sub = get_font(14)
    font_label = get_font(15)
    font_num = get_font(14)

    # 标题与副标题
    draw.text((40, 25), "图表 1：2022-2025E 华芯科技各业务板块营收及毛利率趋势", fill="#1a1a1a", font=font_title)
    draw.text((40, 58), "单位：亿元人民币（柱状图） / 毛利率 %（括号内标注） | 数据来源：公司财报、FinSight 研究所预测", fill="#666666", font=font_sub)

    # 图例
    draw.rectangle([620, 30, 642, 46], fill="#2563eb")
    draw.text((650, 28), "AI算力芯片营收", fill="#333333", font=font_sub)
    draw.rectangle([780, 30, 802, 46], fill="#93c5fd")
    draw.text((810, 28), "传统消费电子营收", fill="#333333", font=font_sub)

    # 坐标轴区域
    left, bottom, right, top = 90, 460, 900, 110
    draw.line([(left, top), (left, bottom)], fill="#333333", width=2)
    draw.line([(left, bottom), (right, bottom)], fill="#333333", width=2)

    # Y轴刻度 (0 到 100 亿元)
    max_val = 100
    for y_val in range(0, 101, 20):
        y_pos = bottom - int((y_val / max_val) * (bottom - top))
        draw.line([(left, y_pos), (right, y_pos)], fill="#e5e7eb", width=1)
        draw.text((left - 45, y_pos - 10), f"{y_val}", fill="#555555", font=font_sub)

    # 数据：年份、(AI算力芯片营收, 传统消费电子营收, 综合毛利率)
    # 故意设置清晰的数值，方便后续做 RAG 问答和计算器复合增长率校验
    data = [
        ("2022A", 12.5, 45.0, "38.2%"),
        ("2023A", 28.0, 42.0, "44.5%"),
        ("2024A", 64.0, 39.5, "53.8%"),
        ("2025E", 92.0, 38.0, "58.4%"),
    ]

    step_x = (right - left) // len(data)
    bar_w = 48

    for idx, (year, ai_rev, trad_rev, margin) in enumerate(data):
        center_x = left + step_x * idx + step_x // 2

        # AI 算力芯片柱子
        h_ai = int((ai_rev / max_val) * (bottom - top))
        x1_ai = center_x - bar_w - 4
        y1_ai = bottom - h_ai
        draw.rectangle([x1_ai, y1_ai, x1_ai + bar_w, bottom], fill="#2563eb")
        draw.text((x1_ai + 4, y1_ai - 24), f"{ai_rev}", fill="#1d4ed8", font=font_num)

        # 传统消费电子柱子
        h_tr = int((trad_rev / max_val) * (bottom - top))
        x1_tr = center_x + 4
        y1_tr = bottom - h_tr
        draw.rectangle([x1_tr, y1_tr, x1_tr + bar_w, bottom], fill="#93c5fd")
        draw.text((x1_tr + 4, y1_tr - 24), f"{trad_rev}", fill="#3b82f6", font=font_num)

        # 年份与毛利率标注
        draw.text((center_x - 25, bottom + 14), year, fill="#111111", font=font_label)
        draw.text((center_x - 52, bottom + 38), f"毛利率: {margin}", fill="#dc2626", font=font_sub)

    # 底部注释（测试多模态模型对小字注释的捕捉能力）
    draw.text(
        (40, 522),
        "注：2024A公司总营收为103.5亿元（AI算力占比首次突破60%）；2025E为机构一致预期值，不包含海外并购贡献。",
        fill="#4b5563",
        font=font_sub,
    )

    chart_path = CHARTS_DIR / "huaxin_revenue_chart.png"
    img.save(chart_path)
    print(f"[OK] 已生成高分辨率模拟研报图表: {chart_path}")
    return chart_path


def create_sample_pdf(chart_path: Path) -> Path:
    pdf_path = ROOT_DIR / "data" / "sample_tech_report.pdf"
    doc = fitz.open()

    # 第一页：包含文字概述与嵌入的核心图表
    page1 = doc.new_page(width=595, height=842)  # A4
    font_file = "C:/Windows/Fonts/msyh.ttc" if Path("C:/Windows/Fonts/msyh.ttc").exists() else None

    title_text = (
        "华芯科技 (688999.SH) 2024年度深度跟踪研报\n\n"
        "一、核心投资逻辑：AI算力芯片放量驱动盈利能力跃升\n"
        "2024年公司实现跨越式增长，第二代云端训练与推理芯片 HX-800 在国内主流智算中心完成规模化交付。\n"
        "传统纯文本摘要往往遗漏分板块的具体数值，详细分业务营收与毛利率演进请参见下方【图表 1】。\n\n"
        "二、研发投入与产能保障\n"
        "公司在2024年研发费用达18.6亿元，同比增长34.8%，先进封装产能已锁定至2025年四季度。"
    )
    page1.insert_textbox(
        fitz.Rect(45, 45, 550, 260),
        title_text,
        fontsize=11.5,
        fontname="china-ss",
         fontfile=font_file,
    )

    # 将图表作为图片嵌入 PDF 页面中部（真实研报最常见的排版，纯文本解析器无法读取图片里的数字！）
    page1.insert_image(fitz.Rect(45, 270, 550, 565), filename=str(chart_path))

    footer_text = (
        "三、风险提示\n"
        "1. 下游智算中心招标进度不及预期；2. 先进制程晶圆代工价格波动风险；3. 传统消费电子需求持续疲软。"
    )
    page1.insert_textbox(
        fitz.Rect(45, 590, 550, 760),
        footer_text,
        fontsize=11,
        fontname="china-ss",
        fontfile=font_file,
    )

    doc.save(pdf_path)
    doc.close()
    print(f"[OK] 已生成包含内嵌图表的研报 PDF: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    chart = create_sample_chart()
    create_sample_pdf(chart)
