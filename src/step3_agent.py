"""
【第 3 关】用 LangGraph 搭建"会算账、会自查"的研报问答 Agent

状态图：
   retrieve ─► reason ─► calculate ─► answer ─► verify ─┬─(数字都有出处)──► END
                  ▲                                     │
                  └────── visual_check ◄──(有幻觉数字且还能重试)┘

  retrieve     多路召回 top-k（文本+图表摘要）
  reason       LLM 只负责"从资料里摘数字 + 列算式"（输出经 Pydantic 校验）
  calculate    Python 精确计算（模型不做算术，杜绝计算幻觉）
  answer       基于资料与计算结果组织答案
  verify       自省：答案中的每个数字必须能在资料或计算结果里找到出处
  visual_check 校验失败时，回看原图（VLM 直接看图回答），把结果加入资料后重新推理

运行： python src/step3_agent.py "问题"
"""
import sys
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import ask_vlm, chat, parse_json  # noqa: E402
from step2_search_demo import search  # noqa: E402
from tools import safe_calc, ungrounded_numbers  # noqa: E402

MAX_RETRY = 1


class Plan(BaseModel):
    """reason 节点的输出结构（Pydantic 校验：格式不对会抛错并触发兜底）"""
    facts: str = ""
    expression: str = ""


class AgentState(TypedDict, total=False):
    question: str
    hits: list          # 检索结果
    contexts: str       # 拼好的资料文本
    plan: Plan
    calc_result: float | None
    answer: str
    bad_numbers: list
    retries: int
    trace: list         # 执行轨迹，评测/展示用


def log(state, msg):
    state.setdefault("trace", []).append(msg)
    print("  ·", msg)


# ---------- 节点 ----------
def retrieve(state: AgentState):
    hits = search(state["question"], k=4)
    contexts = "\n\n".join(f"[资料{i+1}|{h['meta']['source']}|{h['meta']['type']}]\n{h['text']}" for i, h in enumerate(hits))
    log(state, f"retrieve：召回 {len(hits)} 条，来源 {[h['meta']['type'] for h in hits]}")
    return {"hits": hits, "contexts": contexts, "retries": state.get("retries", 0), "trace": state.get("trace", [])}


def reason(state: AgentState):
    prompt = f"""你是金融研报分析助手。根据【资料】回答【问题】的第一步：
1. facts：从资料中摘出回答问题所需的原始数字，写清楚含义（如"AI算力芯片营收2022A=12.5亿元"）。
2. expression：如果问题需要计算（增长率、倍数、占比、差值等），写一个只含数字和 + - * / ** () 的 Python 算术表达式，
   例如复合增长率写 (92.0/12.5)**(1/3)-1；不需要计算则留空字符串。不要自己算结果。
   注意：只有题目明确问“复合/年均增长率”时才用开 n 次方（n=年数）；普通“增长了百分之多少/同比/环比”一律用 终值/初值-1，不要开方。
只输出 JSON：{{"facts": "...", "expression": "..."}}
facts 必须保留资料中的原始单位。英文 billion = 十亿美元，million = 百万美元；不能把 billion 当成 亿美元。

【资料】
{state['contexts']}

【问题】{state['question']}"""
    try:
        plan = Plan(**parse_json(chat(prompt)))
    except (ValueError, ValidationError) as e:
        log(state, f"reason：输出格式错误，兜底为空计划（{type(e).__name__}）")
        plan = Plan()
    log(state, f"reason：expression={plan.expression!r}")
    return {"plan": plan}


def calculate(state: AgentState):
    expr = state["plan"].expression.strip()
    if not expr:
        return {"calc_result": None}
    try:
        result = safe_calc(expr)
        log(state, f"calculate：{expr} = {result:.6g}")
        return {"calc_result": result}
    except Exception as e:  # 表达式不合法：不崩溃，交给后面的校验去处理
        log(state, f"calculate：表达式无法计算（{e}）")
        return {"calc_result": None}


def answer(state: AgentState):
    calc = state.get("calc_result")
    calc_txt = f"\n【精确计算结果】{state['plan'].expression} = {calc:.6g}（若是比例/增速请换算成百分数）" if calc is not None else ""
    prompt = f"""请回答问题。要求：只能使用【资料】【摘取的数字】【精确计算结果】里出现的数字，不要编造；
结果统一保留两位小数；同一个结论只给一种精度的结果，且必须与算式一致。
严格保留资料的单位，并按问题要求的单位回答：英文 billion = 十亿美元，million = 百万美元；不要把 billion 当成 亿美元。倍数不带货币单位，百分比需乘以 100 后加 %。
依据里提到原始金额时也必须使用相同单位；如果只需展示算式，可以列无单位数字并引用报告与图表，避免自行改写原始金额单位。
简要写出依据（来自哪份报告的文字还是图表）。

【资料】
{state['contexts']}

【摘取的数字】{state['plan'].facts}{calc_txt}

【问题】{state['question']}"""
    return {"answer": chat(prompt)}


def verify(state: AgentState):
    bad = ungrounded_numbers(state["answer"], state["contexts"] + state["plan"].facts, state.get("calc_result"))
    log(state, f"verify：无出处数字 {bad if bad else '无'}")
    return {"bad_numbers": bad}


def visual_check(state: AgentState):
    """回看原图：取排名最靠前的图表原图，让 VLM 针对问题直接读图，结果追加进资料。"""
    chart_hits = [h for h in state["hits"] if h["meta"]["type"] == "chart"]
    extra = ""
    if chart_hits:
        path = chart_hits[0]["meta"]["image_path"]
        extra = ask_vlm(path, f"请只根据这张图表回答，并列出用到的所有数值：{state['question']}")
        log(state, f"visual_check：回看原图 {Path(path).name}")
    else:
        log(state, "visual_check：没有可回看的图表")
    return {"contexts": state["contexts"] + f"\n\n[资料-原图复核]\n{extra}", "retries": state["retries"] + 1}


def route_after_verify(state: AgentState):
    if state["bad_numbers"] and state["retries"] < MAX_RETRY:
        return "visual_check"
    return END


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("retrieve", retrieve), ("reason", reason), ("calculate", calculate),
                     ("answer", answer), ("verify", verify), ("visual_check", visual_check)]:
        g.add_node(name, fn)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "reason")
    g.add_edge("reason", "calculate")
    g.add_edge("calculate", "answer")
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", route_after_verify, {"visual_check": "visual_check", END: END})
    g.add_edge("visual_check", "reason")
    return g.compile()


def ask(question: str) -> AgentState:
    return build_graph().invoke({"question": question, "trace": []})


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "华芯科技AI算力芯片营收从2022年到2025E的复合年增长率是多少？"
    print(f"问题：{q}")
    out = ask(q)
    print(f"\n最终答案：\n{out['answer']}")
