# FinSight-Agent：研报图表深度问答智能体

针对研报 PDF 中核心财务数据常常只存在于**图表图片**里、纯文本 RAG 读不到、大模型直接做多步算术又容易算错的问题，实现了一个端到端的多模态 RAG + Agent 系统。

## 架构

```
PDF ─► PyMuPDF 抽正文/图片 ─► VLM(glm-4v-flash) 图表→JSON ─► 拍平为文本 ─► embedding-3 ─► ChromaDB
                                                                                         │
问题 ─► LangGraph:  retrieve ─► reason(列式) ─► calculate(Python) ─► answer ─► verify ─┬─► 输出
                       ▲                                                              │数字无出处
                       └────────────── visual_check(回看原图 VLM) ◄────────────────────┘
```

| 模块 | 文件 | 要点 |
|---|---|---|
| 图表结构化 | `src/step1_vlm_chart_extractor.py` | Base64 传图 + JSON Schema 约束输出 |
| 多模态索引 | `src/step2_build_index.py` | 按小节分块；图表 JSON 拍平成含数字的文本；metadata 保留原图路径用于溯源 |
| Agent | `src/step3_agent.py` | LangGraph 状态图；模型只列式，计算交给 Python |
| 工具 | `src/tools.py` | 基于 `ast` 的安全计算器（不用 eval）；答案数字溯源校验 |
| 评测 | `eval/run_eval.py`、`eval/rescore.py` | 29 题，三系统对比，三种判分口径 |
| 界面 | `app.py` | Streamlit，展示答案、执行轨迹、召回原图 |

## 界面演示

下图由 `scripts/record_demo.py` 启动 Streamlit 和无界面 Chrome 后录制，展示真实示例问题的提交、Agent 回答和图表溯源。

![FinSight-Agent 实际问答演示](assets/demo.gif)

## 快速开始

```bash
pip install -r requirements.txt
# 参考 .env.example，在本地 .env 中填入 OPENAI_API_KEY 等配置
python scripts/generate_sample_report.py   # 生成示例研报
python scripts/generate_corpus.py          # 生成另外 3 份研报 + 标准答案
python src/step2_build_index.py            # 建库
streamlit run app.py                       # 打开界面
python eval/run_eval.py && python eval/rescore.py   # 合成数据评测
python eval/run_real_eval.py --build                # 两份真实报告，独立索引
python eval/run_real_eval.py --run                  # 三系统真实报告评测
python scripts/check_secrets.py                    # 提交前核查暂存区
```

## 合成数据评测（早期版本快照）

29 题（读数 10 + 计算 19），判分为 LLM 裁判（拒答直接判错），Agent 为 prompt 修正后的重跑结果：

以下数据来自真实报告测试及后续提示词修改之前的版本；它不代表当前代码重新运行后的成绩。

| 系统 | 宽松判分 | LLM 裁判 |
|---|---|---|
| A 纯文本 RAG | 0/29 | 0/29 |
| B 多模态 RAG（单次回答） | 25/29（86%） | 26/29（90%） |
| C FinSight-Agent | 28/29（97%） | 28/29（97%） |

B 与 C 仅差 2 题，样本小，不构成显著差异；Agent 的主要价值体现在计算题的稳定性与可溯源上。Agent 唯一错题：Q19（取错起始值）。

**局限（请如实阅读）**
- 评测集为 4 份**合成研报**、29 题，样本小，差距需谨慎解读。
- 纯文本 RAG 基线得分接近 0，是因为数据只放在图里（by design），它只能说明“图表信息不能丢”。
- 更有意义的对比是：单次多模态 RAG vs 本 Agent（检索内容相同）。
- 校验节点只检查“答案数字是否有出处”，**不检查算式本身是否正确**（算式错但结果被当作“计算结果”也会通过）。
- 模型输出有随机性，单次评测结果会波动。

## 真实报告测试

这组测试使用两份公开、带图表的原始 PDF。人工查看对应页面后，逐项标注图表数值、答案单位和计算公式，见 [`data/real/benchmark.json`](data/real/benchmark.json)。来源分别是 [Stanford HAI《AI Index 2025》](https://hai.stanford.edu/assets/files/hai_ai_index_report_2025.pdf) 第 256 个 PDF 页面（印刷页码 255）的生成式 AI 投资图，以及 [Two Seas Capital 的 Core Scientific 投资演示](https://www.sec.gov/Archives/edgar/data/1839341/000090266425004391/p25-2173dfan14a.pdf) 第 52 页的收入和调整后 EBITDA 图。两份 PDF 的 SHA-256 记录在标注文件中，Stanford 原件依其 [CC BY-ND 4.0 许可](https://hai.stanford.edu/ai-index/2025-ai-index-report) 保持不变；测试时生成的图表裁剪图不提交。

共 6 题：读数 2 题、计算 4 题。人工判分要求**最终结论、单位、算术和引用依据同时正确**，不能因为答案的中间步骤碰巧出现标准数字就算对。首次三系统对比的原始回答在 [`results.json`](data/real/results.json)，逐题判分在 [`manual_review.json`](data/real/manual_review.json)：

| 首次运行 | 正确数 |
|---|---:|
| 纯文本 RAG | 2/6 |
| 多模态 RAG | 3/6 |
| FinSight-Agent | 3/6 |

首次运行暴露了英文 `billions of US dollars` 被写成“亿美元”、同页两张图漏掉一张、百分比公式中的 `100` 被溯源校验误报等问题。之后增加单位提示、分图入库并修复百分比校验。开发复测只跑了 Agent，结果为 **4/6**，详见 [`results_final.json`](data/real/results_final.json) 和 [`manual_review_final.json`](data/real/manual_review_final.json)。复测改动了索引与提示词，因此不能把它与首次运行的 A/B 基线直接比较。

仍有两个错误：一题把 `29.04 十亿美元` 错换算成 `2.904 十亿美元`；另一题最终倍数正确，但依据中的金额单位错误。视觉模型还会给未标数值的曲线点补出近似数字。数字溯源校验无法验证语义单位或算式取值是否正确。这两份材料分别是行业报告和投资演示，样本量小，不能外推为真实券商研报的总体准确率。

运行录制脚本需要本机 Chrome；执行 `python scripts/record_demo.py` 会覆盖 `assets/demo.gif`，并使用已建好的合成数据索引。
