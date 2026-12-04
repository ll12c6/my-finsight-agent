"""
【第 1 关】：你的第一个多模态大模型 API 调用 & 图表结构化提取器 (Chart-to-JSON)

为什么这关对简历很重要？
普通文本 RAG 读取 PDF 时，遇到图片格式的柱状图/折线图会直接跳过，导致丢掉核心财务数据。
工业界多模态 RAG 的第一步，就是用视觉大模型 (VLM) 把图片转成结构化的 JSON 数据（包含标题、坐标轴、全部数据点、趋势结论），
这样既能被文本向量检索搜到，又能让后续的 Agent 拿去做精确的数学计算。

本脚本支持：
1. OpenAI (GPT-4o / GPT-4o-mini) —— 环境变量 OPENAI_API_KEY
2. Google Gemini (gemini-2.5-flash / gemini-2.0-flash) —— 环境变量 GEMINI_API_KEY
3. 国内兼容 OpenAI 接口的平台（智谱 GLM-4V-Flash 免费版 / 阿里通义千问 Qwen-VL） —— 环境变量 OPENAI_API_KEY + OPENAI_BASE_URL
"""
import base64
import json
import os
from pathlib import Path
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
CHART_PATH = ROOT_DIR / "data" / "charts" / "huaxin_revenue_chart.png"


def load_dotenv_file():
    """轻量级读取项目根目录下的 .env 文件，无需依赖第三方库"""
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and not os.getenv(k):
            os.environ[k] = v


# 我们要求多模态大模型严格输出的 JSON 结构提示词（Prompt Engineering 中的 Structured Output 技巧）
SYSTEM_PROMPT = """你是一位顶级的金融研报多模态解析专家。
请仔细观察用户上传的研报图表，提取所有文字、数值、图例和底部注释，并严格按照以下 JSON 格式输出（不要输出多余的 markdown 解释）。
只记录图中明确标注的精确数值；没有数值标签的曲线点不要按坐标轴估算或补造数值。保留原图单位，不自行换算。
{
  "chart_title": "图表完整标题",
  "chart_type": "柱状图/折线图/饼图/复合图",
  "unit": "数据单位",
  "data_series": [
    {
      "time_or_category": "横轴类别（如年份 2022A）",
      "metrics": {
        "指标名称1": 数值或字符串,
        "指标名称2": 数值或字符串
      }
    }
  ],
  "footnotes": "图表底部的重要注释信息",
  "key_insights": "基于图表数据的2-3句核心趋势总结（用于向量检索摘要）"
}"""


def encode_image_to_base64(image_path: Path) -> str:
    """将本地图片编码为 Base64 字符串，这是给大模型 API 传本地图片的标准做法"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_gemini_vlm(image_path: Path, api_key: str, model: str = "gemini-2.5-flash") -> dict:
    """使用原生 HTTP 请求调用 Google Gemini 多模态接口（无需安装沉重的 SDK，代码最清晰）"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    b64_img = encode_image_to_base64(image_path)

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": SYSTEM_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64_img,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",  # 强制 Gemini 返回合法 JSON
        },
    }
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw_text)


def call_openai_compatible_vlm(
    image_path: Path,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
) -> dict:
    """
    调用 OpenAI 或兼容 OpenAI 格式的多模态接口
    （支持 OpenAI GPT-4o、智谱 glm-4v-flash、阿里 qwen-vl-max 等）
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    b64_img = encode_image_to_base64(image_path)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": SYSTEM_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                    },
                ],
            }
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    raw_text = resp.json()["choices"][0]["message"]["content"].strip()
    # 清理可能附带的 ```json 代码块包裹
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()
    return json.loads(raw_text)


def extract_chart_to_json(image_path: Path = CHART_PATH) -> dict:
    """自动检测 .env 或环境变量中的 API Key 并调用对应的多模态模型"""
    load_dotenv_file()
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    vlm_model = os.getenv("VLM_MODEL", "")

    if gemini_key:
        model = vlm_model or "gemini-2.5-flash"
        print(f"[*] 检测到 GEMINI_API_KEY，正在调用 Google Gemini ({model}) 解析图表...")
        return call_gemini_vlm(image_path, gemini_key, model=model)
    elif openai_key:
        model = vlm_model or ("glm-4v-flash" if "bigmodel.cn" in base_url else "gpt-4o-mini")
        print(f"[*] 检测到 OPENAI_API_KEY，正在调用 ({model} @ {base_url}) 解析图表...")
        return call_openai_compatible_vlm(image_path, openai_key, base_url=base_url, model=model)
    else:
        raise RuntimeError(
            "未检测到 API Key！请先在终端或 .env 中设置 GEMINI_API_KEY 或 OPENAI_API_KEY。"
        )


if __name__ == "__main__":
    print(f"目标图表路径: {CHART_PATH}")
    result = extract_chart_to_json(CHART_PATH)
    output_json_path = ROOT_DIR / "data" / "charts" / "huaxin_revenue_chart_parsed.json"
    output_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✅ 多模态图表结构化提取成功！解析结果如下：")
    print(json.dumps(result, ensure_ascii=False, indent=2))
