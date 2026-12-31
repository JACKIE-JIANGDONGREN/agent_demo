"""基础功能测试（演示模式下运行，无需 API-KEY）。

运行：
    python -m pytest tests/ -q
或：
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 强制演示模式，并关闭流式演示的延时
# （用空字符串占位，避免被本地 .env 中的真实 Key 覆盖）
os.environ["DASHSCOPE_API_KEY"] = ""
os.environ["DEMO_STREAM_DELAY"] = "0"

from app import app  # noqa: E402


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("LangChain", html)
        self.assertIn("通义千问", html)

    def test_status(self):
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["mode"], "demo")
        self.assertFalse(data["configured"])
        self.assertEqual(data["model"], "qwen-plus")

    def test_chat_empty_question(self):
        resp = self.client.post("/api/chat", json={"question": "  "})
        self.assertEqual(resp.status_code, 400)

    def test_chat_demo(self):
        resp = self.client.post("/api/chat", json={"question": "夏天适合吃什么水果?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("西瓜", data["answer"])
        self.assertEqual(data["mode"], "demo")

    def test_chat_stream(self):
        resp = self.client.post("/api/chat/stream", json={"question": "夏天适合吃什么水果?"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.content_type)
        body = resp.get_data(as_text=True)
        self.assertIn("event: meta", body)
        self.assertIn("event: token", body)
        self.assertIn("event: done", body)
        self.assertIn("西瓜", body)

    def test_chat_stream_empty_question(self):
        resp = self.client.post("/api/chat/stream", json={"question": ""})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
