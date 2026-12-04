"""
重新判分（不重新调用被测系统，直接读取 data/eval_results.json）

三种判分口径：
  1. 宽松：回答里任意一个数字对得上标准答案（会高估）
  2. 首数字：剔除年份/Qn 后的第一个数字（对"先写推导"的回答不公平，仅作参考）
  3. LLM 裁判（推荐，最接近人工）：让文本模型只看回答的【最终结论】是否等于标准答案，
     结果缓存在 data/eval_judge.json

运行： python eval/rescore.py
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))
from llm import chat, parse_json  # noqa: E402
from run_eval import QUESTIONS, SYSTEMS, is_correct  # noqa: E402

RESULT_PATH = ROOT / "data" / "eval_results.json"
JUDGE_PATH = ROOT / "data" / "eval_judge.json"


def first_number(answer: str):
    text = answer.replace(",", "")
    text = re.sub(r"Q[1-4]|图表\s*\d+|【?资料\s*\d+】?|第[一二三四1-4]季度", " ", text)  # 先去 Qn，再去年份
    text = re.sub(r"20\d\d[A-Za-z]?", " ", text)
    m = re.search(r"\d+(?:\.\d+)?", text)
    return float(m.group(0)) if m else None


def is_first_number_ok(answer: str, expected: float) -> bool:
    x = first_number(answer)
    return x is not None and abs(x - expected) <= max(0.01 * abs(expected), 0.06)


JUDGE_PROMPT = """你是严格的阅卷老师。判断【回答】的最终结论是否与【标准答案】一致。
规则：只看回答最终给出的结论数值；中间步骤里出现正确数字不算；允许四舍五入误差（相对误差1%内）；
单位/百分号不同但数值等价算一致（如 0.2453 与 24.53% 一致）；回答说无法确定算不一致。
只输出 JSON：{{"correct": true 或 false}}

【题目】{q}
【标准答案】{exp}
【回答】{ans}"""


def judge(item) -> bool:
    if "无法确定" in item["answer"] or not item["answer"].strip():  # 拒答直接判错（小模型裁判会把拒答误判为对）
        return False
    for i in range(3):
        try:
            out = parse_json(chat(JUDGE_PROMPT.format(q=item["q"], exp=item["expected"], ans=item["answer"][:1500])))
            return bool(out["correct"])
        except Exception:
            time.sleep(2 * (i + 1))
    return False


if __name__ == "__main__":
    results = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    cache = json.loads(JUDGE_PATH.read_text(encoding="utf-8")) if JUDGE_PATH.exists() else {}
    n = len(QUESTIONS)
    keys = [f"{i}|{s}" for i in range(n) for s in SYSTEMS if f"{i}|{s}" not in cache]

    def work(k):
        return k, judge(results[k])

    with ThreadPoolExecutor(max_workers=3) as ex:
        for k, ok in ex.map(work, keys):
            cache[k] = ok
    JUDGE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'系统':<12}{'宽松':>12}{'首数字':>12}{'LLM裁判':>12}")
    for s in SYSTEMS:
        rows = [(results[f"{i}|{s}"], cache[f"{i}|{s}"]) for i in range(n)]
        a = sum(is_correct(r["answer"], r["expected"]) for r, _ in rows)
        b = sum(is_first_number_ok(r["answer"], r["expected"]) for r, _ in rows)
        c = sum(j for _, j in rows)
        print(f"{s:<12}{f'{a}/{n} {a/n:.0%}':>12}{f'{b}/{n} {b/n:.0%}':>12}{f'{c}/{n} {c/n:.0%}':>12}")

    print("\n--- LLM 裁判判错的题（请人工抽查）---")
    for s in ("B_mm_rag", "C_agent"):
        for i in range(n):
            if not cache[f"{i}|{s}"]:
                r = results[f"{i}|{s}"]
                print(f"[{s}] Q{i} 标准答案={r['expected']} | {r['q']}\n     回答开头：{r['answer'][:100]!r}")
