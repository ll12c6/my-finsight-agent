"""LLM 调用封装：文本对话 + 看图问答（都走 OpenAI 兼容接口，智谱免费模型）。"""
import base64
import json
import os
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_vlm_chart_extractor import load_dotenv_file  # noqa: E402


def _post(messages: list, model: str) -> str:
    load_dotenv_file()
    base = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
        json={"model": model, "messages": messages, "temperature": 0.1},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def chat(prompt: str, system: str = "") -> str:
    """纯文本对话"""
    load_dotenv_file()
    model = os.getenv("TEXT_MODEL", "glm-4-flash")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return _post(msgs, model)


def ask_vlm(image_path: str, question: str) -> str:
    """看图问答：把原图和问题一起发给视觉模型（Agent 的"回看原图"能力）"""
    load_dotenv_file()
    model = os.getenv("VLM_MODEL") or "glm-4v-flash"
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    content = [
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]
    return _post([{"role": "user", "content": content}], model)


def parse_json(text: str) -> dict:
    """从模型回复里抠出第一个 JSON 对象（模型常会多输出 ```json 包裹或解释文字）"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"回复中没有 JSON：{text[:100]}")
    return json.loads(m.group(0))
