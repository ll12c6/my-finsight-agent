"""
【第 4 关】评测：30 道题，对比三个系统
  A. 纯文本 RAG（基线）  只检索 PDF 正文 → LLM 直接答
  B. 多模态 RAG（单次）  检索正文+图表摘要 → LLM 直接答（没有计算器/自省）
  C. FinSight-Agent      LangGraph：检索→列式→Python计算→回答→数字溯源校验→必要时回看原图

题目答案由 data/ground_truth.json 里的真值（及 华芯 的图表数据）直接算出，不靠人工标注。
判分：回答里出现与标准答案相符的数字（容差 1% 或 0.06）即算对；年份不计。
运行： python eval/run_eval.py      （结果缓存到 data/eval_results.json，可断点续跑）
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from llm import chat  # noqa: E402
from step2_search_demo import search  # noqa: E402
from step3_agent import ask  # noqa: E402
from tools import numbers_in  # noqa: E402

RESULT_PATH = ROOT / "data" / "eval_results.json"

# 图表真值（与 generate_*.py 中的数据一致）
HX_AI = {"2022A": 12.5, "2023A": 28.0, "2024A": 64.0, "2025E": 92.0}
HX_TR = {"2022A": 45.0, "2023A": 42.0, "2024A": 39.5, "2025E": 38.0}
HX_GM = {"2022A": 38.2, "2023A": 44.5, "2024A": 53.8, "2025E": 58.4}
YJ_P = {"2021A": 48, "2022A": 82, "2023A": 110, "2024A": 135, "2025E": 168}
YJ_S = {"2021A": 9, "2022A": 22, "2023A": 41, "2024A": 76, "2025E": 118}
LH = {"创新药": 52, "仿制药": 28, "CXO服务": 14, "其他": 6}
LH_TOTAL = 86.0
XH = {"Q1": 18.2, "Q2": 21.5, "Q3": 25.9, "Q4": 31.4}
XH_G = {"Q1": 12.0, "Q2": 18.5, "Q3": 24.3, "Q4": 33.1}

R = lambda a, b: round((a / b - 1) * 100, 2)  # noqa: E731  增长率%
QUESTIONS = [
    # ---- 读数题（答案直接印在图里）----
    ("read", "华芯科技2023A传统消费电子营收是多少亿元？", HX_TR["2023A"]),
    ("read", "华芯科技2025E综合毛利率是多少？", HX_GM["2025E"]),
    ("read", "华芯科技2022A的AI算力芯片营收是多少亿元？", HX_AI["2022A"]),
    ("read", "云景新能源2023A储能电池出货量是多少GWh？", YJ_S["2023A"]),
    ("read", "云景新能源2021A动力电池出货量是多少GWh？", YJ_P["2021A"]),
    ("read", "澜海生物2024年创新药收入占总营收的比例是多少？", LH["创新药"]),
    ("read", "澜海生物2024年CXO服务收入占总营收的比例是多少？", LH["CXO服务"]),
    ("read", "星河云2024Q3营收是多少亿元？", XH["Q3"]),
    ("read", "星河云2024Q2营收同比增速是多少？", XH_G["Q2"]),
    ("read", "星河云2024Q4营收同比增速是多少？", XH_G["Q4"]),
    # ---- 计算题（需要多个数字 + 算术）----
    ("calc", "华芯科技AI算力芯片营收从2022A到2025E的复合年增长率是多少？", round(((92 / 12.5) ** (1 / 3) - 1) * 100, 2)),
    ("calc", "华芯科技2024A的AI算力芯片营收占公司总营收（103.5亿元）的比例是多少？", round(64 / 103.5 * 100, 2)),
    ("calc", "云景新能源储能电池出货量从2022A到2025E的复合年增长率是多少？", round(((118 / 22) ** (1 / 3) - 1) * 100, 2)),
    ("calc", "云景新能源2024A动力电池和储能电池出货量合计是多少GWh？", YJ_P["2024A"] + YJ_S["2024A"]),
    ("calc", "云景新能源2025E储能电池出货量是2022A的多少倍？", round(118 / 22, 2)),
    ("calc", "澜海生物2024年创新药收入是多少亿元？（总营收86.0亿元）", round(LH_TOTAL * 0.52, 2)),
    ("calc", "澜海生物2024年仿制药收入是多少亿元？（总营收86.0亿元）", round(LH_TOTAL * 0.28, 2)),
    ("calc", "星河云2024年全年营收合计是多少亿元？", round(sum(XH.values()), 2)),
    ("calc", "星河云2024Q4营收相比Q1增长了百分之多少？", R(XH["Q4"], XH["Q1"])),
    ("calc", "华芯科技传统消费电子营收2025E相比2022A下降了百分之多少？", round((1 - 38 / 45) * 100, 2)),
    ("calc", "云景新能源2025E储能电池出货量占动力与储能合计出货量的比例是多少？", round(118 / (168 + 118) * 100, 2)),
    ("calc", "星河云2024Q4营收相比Q3环比增长了百分之多少？", R(XH["Q4"], XH["Q3"])),
    ("calc", "华芯科技AI算力芯片营收2024A相比2023A同比增长了百分之多少？", R(64, 28)),
    ("calc", "澜海生物创新药收入占比比仿制药收入占比高多少个百分点？", 52 - 28),
    ("calc", "云景新能源动力电池出货量从2022A到2024A增加了多少GWh？", YJ_P["2024A"] - YJ_P["2022A"]),
    ("calc", "星河云2024Q2营收比Q1增加了多少亿元？", round(XH["Q2"] - XH["Q1"], 2)),
    ("calc", "华芯科技综合毛利率从2022A到2025E提升了多少个百分点？", round(HX_GM["2025E"] - HX_GM["2022A"], 2)),
    ("calc", "澜海生物2024年CXO服务收入是多少亿元？（总营收86.0亿元）", round(LH_TOTAL * 0.14, 2)),
    ("calc", "云景新能源储能电池出货量2025E是2021A的多少倍？", round(118 / 9, 2)),
]


def is_correct(answer: str, expected: float) -> bool:
    tol = max(0.01 * abs(expected), 0.06)
    nums = [x for x in numbers_in(answer) if not (1900 <= x <= 2100)]
    return any(abs(x - expected) <= tol for x in nums)


ANSWER_PROMPT = """根据【资料】回答【问题】。需要计算时请自己计算，结果保留两位小数。
如果资料里找不到所需数据，直接回答“资料中没有相关数据，无法确定”，不要编造。

【资料】
{ctx}

【问题】{q}"""


def run_baseline(q: str) -> dict:
    hits = search(q, k=4, only_type="text")
    ctx = "\n\n".join(h["text"] for h in hits)
    return {"answer": chat(ANSWER_PROMPT.format(ctx=ctx, q=q))}


def run_mm_rag(q: str) -> dict:
    hits = search(q, k=4)
    ctx = "\n\n".join(h["text"] for h in hits)
    return {"answer": chat(ANSWER_PROMPT.format(ctx=ctx, q=q))}


def run_agent(q: str) -> dict:
    out = ask(q)
    return {"answer": out["answer"], "retries": out.get("retries", 0), "trace": out.get("trace", [])}


SYSTEMS = {"A_text_rag": run_baseline, "B_mm_rag": run_mm_rag, "C_agent": run_agent}


def call_with_retry(fn, q, tries=3):
    for i in range(tries):
        try:
            return fn(q)
        except Exception as e:  # 免费接口偶发限流/超时，等一下重试
            err = repr(e)
            time.sleep(3 * (i + 1))
    return {"answer": "", "error": err}


def main():
    results = json.loads(RESULT_PATH.read_text(encoding="utf-8")) if RESULT_PATH.exists() else {}
    jobs = [(i, s) for i in range(len(QUESTIONS)) for s in SYSTEMS if f"{i}|{s}" not in results]
    print(f"待运行 {len(jobs)} 个任务（共 {len(QUESTIONS) * len(SYSTEMS)}）")

    def work(job):
        i, s = job
        kind, q, exp = QUESTIONS[i]
        res = call_with_retry(SYSTEMS[s], q)
        res.update({"q": q, "kind": kind, "expected": exp, "correct": is_correct(res["answer"], exp)})
        return f"{i}|{s}", res

    with ThreadPoolExecutor(max_workers=3) as ex:
        for n, (key, res) in enumerate(ex.map(work, jobs), 1):
            results[key] = res
            RESULT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{n}/{len(jobs)}] {key} {'✓' if res['correct'] else '✗'}")

    # ---- 汇总 ----
    print("\n==== 结果汇总（准确率）====")
    print(f"{'系统':<12}{'总体':>10}{'读数题':>10}{'计算题':>10}")
    for s in SYSTEMS:
        rows = [results[f"{i}|{s}"] for i in range(len(QUESTIONS))]
        def acc(rs):
            return f"{sum(r['correct'] for r in rs)}/{len(rs)} {sum(r['correct'] for r in rs) / len(rs):.0%}"
        print(f"{s:<12}{acc(rows):>10}{acc([r for r in rows if r['kind']=='read']):>10}{acc([r for r in rows if r['kind']=='calc']):>10}")
    agent_rows = [results[f"{i}|C_agent"] for i in range(len(QUESTIONS))]
    print(f"\nAgent 触发回看原图重试：{sum(r.get('retries', 0) > 0 for r in agent_rows)} 题")


if __name__ == "__main__":
    main()
