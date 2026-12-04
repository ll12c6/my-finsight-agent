"""Record the running Streamlit app as a short GIF using headless Chrome CDP.

Requires Chrome, websocket-client, Pillow, and the existing synthetic index.
The browser clicks a sample question and waits for the actual Agent response.
"""
import base64
import json
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import requests
import websocket
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
GIF = ROOT / "assets" / "demo.gif"


class CDP:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=30, suppress_origin=True, http_proxy_host=None)
        self.seq = 0

    def call(self, method, params=None):
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": method, "params": params or {}}))
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == self.seq:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply.get("result", {})

    def js(self, code):
        result = self.call("Runtime.evaluate", {"expression": code, "returnByValue": True, "userGesture": True})
        return result.get("result", {}).get("value")

    def screenshot(self):
        encoded = self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})["data"]
        return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


def wait_for(predicate, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (requests.ConnectionError, websocket.WebSocketTimeoutException):
            pass
        time.sleep(0.5)
    raise TimeoutError("Streamlit demo did not reach the expected state")


def main():
    if not CHROME.exists():
        raise FileNotFoundError(CHROME)
    GIF.parent.mkdir(exist_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="finsight-demo-") as profile:
        app = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
             "--server.headless=true", "--server.port=8502", "--browser.gatherUsageStats=false"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
        )
        chrome = None
        try:
            wait_for(lambda: requests.get("http://127.0.0.1:8502/_stcore/health", timeout=2).ok, 30)
            chrome = subprocess.Popen(
                [str(CHROME), "--headless=new", "--disable-gpu", "--no-first-run",
                 "--no-default-browser-check", "--remote-debugging-port=9223",
                 "--remote-allow-origins=*", f"--user-data-dir={profile}",
                 "--window-size=1280,850", "http://127.0.0.1:8502"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
            )
            wait_for(lambda: requests.get("http://127.0.0.1:9223/json", timeout=2).ok, 30)
            tabs = requests.get("http://127.0.0.1:9223/json", timeout=2).json()
            tab = next(t for t in tabs if t["type"] == "page" and "8502" in t["url"])
            cdp = CDP(tab["webSocketDebuggerUrl"])
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            wait_for(lambda: cdp.js("document.body.innerText.includes('FinSight-Agent：研报图表深度问答')"), 40)
            frames, durations = [], []

            def frame(seconds):
                frames.append(cdp.screenshot().resize((960, 638)))
                durations.append(int(seconds * 1000))

            frame(1200 / 1000)
            clicked = cdp.js("""(() => {let b=[...document.querySelectorAll('button')].find(x=>x.innerText.includes('华芯科技AI算力芯片营收从2022A到2025E')); if(b) b.click(); return !!b})()""")
            if not clicked:
                raise RuntimeError("Sample question button not found")
            wait_for(lambda: cdp.js("[...document.querySelectorAll('input')].some(x=>x.value.includes('华芯科技AI算力芯片营收'))"), 15)
            frame(1)
            clicked = cdp.js("""(() => {let b=[...document.querySelectorAll('button')].find(x=>x.innerText.trim()==='提问'); if(b) b.click(); return !!b})()""")
            if not clicked:
                raise RuntimeError("Ask button not found")
            for _ in range(4):
                time.sleep(0.8)
                frame(0.8)
            wait_for(lambda: cdp.js("document.body.innerText.includes('Python 计算：')"), 180)
            frame(2)
            cdp.js("""[...document.querySelectorAll('summary')].find(x=>x.innerText.includes('Agent 执行轨迹'))?.click()""")
            time.sleep(0.8)
            frame(4)
            frames[0].save(GIF, save_all=True, append_images=frames[1:], duration=durations,
                           loop=0, optimize=True)
            print(f"Saved {GIF} ({GIF.stat().st_size} bytes)")
            cdp.ws.close()
        finally:
            if chrome:
                chrome.terminate()
                try:
                    chrome.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    chrome.kill()
            app.terminate()
            try:
                app.wait(timeout=5)
            except subprocess.TimeoutExpired:
                app.kill()


if __name__ == "__main__":
    main()
