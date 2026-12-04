"""
【第 2 关】多语料 PDF 自动抠图 + 多模态向量索引（Multimodal RAG 的"入库"阶段）

流程：
  PDF ──► ① PyMuPDF 抽取正文（按小节切块）+ 内嵌图片
       ──► ② 每张图调用第1关的 VLM 提取器 → 结构化 JSON → 拍平成可检索文本
       ──► ③ 文本/图表摘要 统一做 embedding（智谱 embedding-3）
       ──► ④ 存入 ChromaDB，metadata 记录 type / page / image_path / source（用于原图溯源）

运行： python src/step2_build_index.py
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import chromadb
import pymupdf
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_vlm_chart_extractor import ROOT_DIR, extract_chart_to_json, load_dotenv_file  # noqa: E402

PDF_PATH = ROOT_DIR / "data" / "sample_tech_report.pdf"
EXTRACT_DIR = ROOT_DIR / "data" / "extracted"
CHROMA_DIR = ROOT_DIR / ".chroma"
COLLECTION_NAME = os.getenv("FINSIGHT_COLLECTION", "finsight_reports")
HEADING = re.compile(r"(?m)^(?=[一二三四五六七八九十]+、)")


# ---------- ① PDF 解析 ----------
def chunk_text(full_text: str) -> list[str]:
    """按“一、二、三、”小节标题切块。
    PDF 排版会在句子中间硬换行，所以块内的换行（标题行除外）要拼回去；
    文档标题拼到每个块前面，保证每个块都带公司名（否则检索时分不清是哪家公司）。"""
    parts = [p.strip() for p in HEADING.split(full_text) if p.strip()]
    if len(parts) <= 1:
        return [full_text.replace("\n", "")]
    head = parts[0].replace("\n", "")
    chunks = []
    for sec in parts[1:]:
        title, _, body = sec.partition("\n")
        chunks.append(f"{head} | {title}：{body.replace(chr(10), '')}")
    return chunks


def parse_pdf(pdf_path: Path):
    """返回 (text_chunks, images)。text_chunks: [(page, text)]，images: [(page, Path)]"""
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    text_chunks, images = [], []
    for page_idx, page in enumerate(doc, start=1):
        for chunk in chunk_text(page.get_text()):
            text_chunks.append((page_idx, chunk))
        for img_idx, img in enumerate(page.get_images(full=True), start=1):
            info = doc.extract_image(img[0])
            out = EXTRACT_DIR / f"{pdf_path.stem}_p{page_idx}_img{img_idx}.{info['ext']}"
            out.write_bytes(info["image"])
            images.append((page_idx, out))
    return text_chunks, images


# ---------- ② 图表 JSON → 可检索文本 ----------
def chart_json_to_text(chart: dict) -> str:
    """把 VLM 输出的结构化 JSON 拍平成含全部数字的文字，向量检索才能命中具体数值。"""
    unit = str(chart.get("unit") or "")
    lower_unit = unit.lower()
    if "billion" in lower_unit and ("dollar" in lower_unit or "$" in lower_unit):
        unit += "（十亿美元；1 billion USD = 10 亿美元）"
    elif ("million" in lower_unit and "dollar" in lower_unit) or lower_unit == "$m":
        unit += "（百万美元；1 million USD = 100 万美元）"
    lines = [f"图表：{chart.get('chart_title', '')}（{chart.get('chart_type', '')}，单位：{unit}）"]
    for row in chart.get("data_series", []):
        kv = "，".join(f"{k}={v}" for k, v in row.get("metrics", {}).items())
        lines.append(f"{row.get('time_or_category', '')}：{kv}")
    if chart.get("footnotes"):
        lines.append(f"注释：{chart['footnotes']}")
    return "\n".join(lines)


def parse_chart_cached(image_path: Path) -> dict:
    """带缓存：同一张图只调用一次 VLM"""
    cache = image_path.with_suffix(".json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            chart = extract_chart_to_json(image_path)
            break
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    cache.write_text(json.dumps(chart, ensure_ascii=False, indent=2), encoding="utf-8")
    return chart


# ---------- ③ Embedding ----------
def embed_texts(texts: list[str]) -> list[list[float]]:
    """调用 OpenAI 兼容的 /embeddings 接口（智谱默认 embedding-3）"""
    load_dotenv_file()
    base = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
    model = os.getenv("EMBED_MODEL", "embedding-3")
    out = []
    for i in range(0, len(texts), 16):  # 分批，避免单次请求过大
        resp = requests.post(
            f"{base}/embeddings",
            headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
            json={"model": model, "input": texts[i:i + 16]},
            timeout=60,
        )
        resp.raise_for_status()
        out += [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]
    return out


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


# ---------- ④ 建库 ----------
def all_pdfs() -> list[Path]:
    return [PDF_PATH] + sorted((ROOT_DIR / "data" / "reports").glob("*.pdf"))


def build_index():
    docs, metas = [], []
    for pdf in all_pdfs():
        text_chunks, images = parse_pdf(pdf)
        print(f"[解析] {pdf.name}：{len(text_chunks)} 个文本块，{len(images)} 张图")
        for page, text in text_chunks:
            docs.append(text)
            metas.append({"type": "text", "page": page, "image_path": "", "source": pdf.name})
        for page, img_path in images:
            chart = parse_chart_cached(img_path)
            docs.append(chart_json_to_text(chart))
            metas.append({"type": "chart", "page": page, "image_path": str(img_path), "source": pdf.name})
    print(f"共 {len(docs)} 条待入库内容，开始 embedding ...")

    embeddings = embed_texts(docs)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:  # 重建前清空旧库，避免残留脏数据
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    col = get_collection()
    col.upsert(ids=[f"doc-{i}" for i in range(len(docs))], documents=docs, embeddings=embeddings, metadatas=metas)
    print(f"已写入 ChromaDB，库内共 {col.count()} 条")


if __name__ == "__main__":
    build_index()
