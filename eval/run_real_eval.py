"""Build an isolated index for two public, chart-bearing reports and run the three systems.

    python eval/run_real_eval.py --build
    python eval/run_real_eval.py --run

The source PDF page numbers, chart crops, and hand-checked answers are in
data/real/benchmark.json. This collection never changes the synthetic index.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import chromadb
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["FINSIGHT_COLLECTION"] = "finsight_real_reports"

from llm import chat  # noqa: E402
from step2_build_index import (  # noqa: E402
    CHROMA_DIR, COLLECTION_NAME, chart_json_to_text, embed_texts,
    parse_chart_cached,
)
from step2_search_demo import search  # noqa: E402
from step3_agent import ask  # noqa: E402

DATA = ROOT / "data" / "real"
BENCHMARK = json.loads((DATA / "benchmark.json").read_text(encoding="utf-8"))
RESULTS = DATA / "results.json"
PROMPT = """根据资料回答问题，计算题请写明算式。找不到所需数值时请明确说无法确定。
资料：\n{context}\n\n问题：{question}"""


def build():
    docs, metas = [], []
    page_dir = DATA / "pages"
    page_dir.mkdir(exist_ok=True)
    for source in BENCHMARK["sources"]:
        pdf = DATA / source["file"]
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"PDF checksum mismatch: {pdf.name}")
        with pymupdf.open(pdf) as report:
            page = report[source["page"] - 1]
            text = page.get_text(sort=True)
            crops = source["crops"] if "crops" in source else [{"name": "chart", "rect": source["crop"]}]
            images = []
            for item in crops:
                image = page_dir / f"{pdf.stem}_p{source['page']}_{item['name']}.png"
                page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(item["rect"]), alpha=False).save(image)
                images.append(image)
        docs.append(f"{source['title']} | page {source['page']}\n{text}")
        metas.append({"type": "text", "source": pdf.name, "page": source["page"], "image_path": ""})
        for image in images:
            chart = parse_chart_cached(image)
            docs.append(f"{source['title']} | page {source['page']}\n{chart_json_to_text(chart)}")
            metas.append({"type": "chart", "source": pdf.name, "page": source["page"], "image_path": str(image)})
        print(f"{pdf.name}: text={len(text)} chars, charts={[p.name for p in images]}", flush=True)
    embeddings = embed_texts(docs)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        pass
    col = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    col.upsert(ids=[f"real-{i}" for i in range(len(docs))], documents=docs, embeddings=embeddings, metadatas=metas)
    print(f"Real report index: {col.count()} documents", flush=True)


def run(output=RESULTS, agent_only=False):
    if chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME).count() != 5:
        raise ValueError("Build the real report index first")
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    for item in BENCHMARK["questions"]:
        q = item["question"]
        results.setdefault(item["id"], {"question": q, "expected": item["expected"], "systems": {}})
        names = ("C_agent",) if agent_only else ("A_text_rag", "B_mm_rag", "C_agent")
        for name in names:
            try:
                if name == "C_agent":
                    state = ask(q)
                    answer = state["answer"]
                    trace = state.get("trace", [])
                else:
                    hits = search(q, k=4, only_type="text" if name == "A_text_rag" else None)
                    context = "\n\n".join(f"[{h['meta']['source']} p.{h['meta']['page']}] {h['text']}" for h in hits)
                    answer = chat(PROMPT.format(context=context, question=q))
                    trace = []
                results[item["id"]]["systems"][name] = {"answer": answer, "trace": trace}
            except Exception as exc:
                results[item["id"]]["systems"][name] = {"error": str(exc)}
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(item["id"], name, results[item["id"]]["systems"][name].get("answer", "ERROR")[:160], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--agent-only", action="store_true", help="rerun just the Agent into --output")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if not args.build and not args.run:
        parser.error("Choose --build or --run")
    if args.build:
        build()
    if args.run:
        run(args.output, args.agent_only)
