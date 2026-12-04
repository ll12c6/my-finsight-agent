"""
【第 2 关】检索演示：提问 → 召回最相关的文本/图表，并显示原图路径（溯源）
运行： python src/step2_search_demo.py "2024年AI算力芯片营收是多少"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step2_build_index import embed_texts, get_collection  # noqa: E402


def search(query: str, k: int = 3, only_type: str | None = None):
    """only_type='text' 时只检索正文（用于纯文本 RAG 基线）"""
    col = get_collection()
    q_emb = embed_texts([query])[0]
    kwargs = {"where": {"type": only_type}} if only_type else {}
    res = col.query(query_embeddings=[q_emb], n_results=k, **kwargs)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "meta": meta, "score": 1 - dist})
    return hits


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "2024年AI算力芯片营收是多少"
    print(f"问题：{q}\n")
    for i, h in enumerate(search(q), 1):
        m = h["meta"]
        print(f"--- Top{i} | 相似度 {h['score']:.3f} | 类型={m['type']} | 第{m['page']}页")
        if m["image_path"]:
            print(f"原图：{m['image_path']}")
        print(h["text"][:300], "\n")
