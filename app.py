"""
【第 5 关】Streamlit 界面：提问 → 展示答案、Agent 执行轨迹、召回的图表原图（溯源）
运行： streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from step3_agent import ask  # noqa: E402

st.set_page_config(page_title="FinSight-Agent", page_icon="📊", layout="wide")
st.title("📊 FinSight-Agent：研报图表深度问答")
st.caption("多模态 RAG + LangGraph（检索 → 列式 → Python 计算 → 数字溯源校验 → 必要时回看原图）")

EXAMPLES = [
    "华芯科技AI算力芯片营收从2022A到2025E的复合年增长率是多少？",
    "云景新能源2025E储能电池出货量占动力与储能合计出货量的比例是多少？",
    "澜海生物2024年创新药收入是多少亿元？（总营收86.0亿元）",
    "星河云2024Q4营收相比Q1增长了百分之多少？",
]
with st.sidebar:
    st.subheader("示例问题")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

question = st.text_input("请输入问题", key="q", placeholder="例如：云景新能源储能电池出货量的复合增长率？")

if st.button("提问", type="primary") and question.strip():
    with st.spinner("Agent 思考中（检索 → 计算 → 校验）…"):
        state = ask(question.strip())
    left, right = st.columns([3, 2])
    with left:
        st.subheader("答案")
        st.markdown(state["answer"])
        plan = state.get("plan")
        if plan and plan.expression:
            st.info(f"Python 计算：`{plan.expression}` = {state.get('calc_result')}")
        if state.get("retries"):
            st.warning("校验发现无出处数字，已回看原图并重新推理。")
        with st.expander("Agent 执行轨迹"):
            for t in state.get("trace", []):
                st.write("•", t)
    with right:
        st.subheader("召回的图表原图（溯源）")
        shown = set()
        for h in state.get("hits", []):
            p = h["meta"]["image_path"]
            if p and p not in shown:
                shown.add(p)
                st.image(p, caption=f"{h['meta']['source']}（相似度 {h['score']:.2f}）")
        if not shown:
            st.write("本次召回结果中没有图表。")
