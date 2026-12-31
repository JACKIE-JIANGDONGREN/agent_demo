"""基础功能测试（演示模式下运行，无需 API-KEY）。

运行：
    python -m pytest tests/ -q
或：
    python -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 强制所有模型进入演示模式，并关闭流式演示的延时
# （用空字符串占位，避免被本地 .env 中的真实 Key 覆盖）
for _key in (
    "DASHSCOPE_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOONSHOT_API_KEY",
    "ZHIPUAI_API_KEY",
    "OPENAI_API_KEY",
):
    os.environ[_key] = ""
os.environ["LLM_PROVIDER"] = "qwen"
os.environ["DEMO_STREAM_DELAY"] = "0"

import llm  # noqa: E402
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
        self.assertIn("providerSelect", html)

    def test_status(self):
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["mode"], "demo")
        self.assertFalse(data["configured"])
        self.assertEqual(data["model"], "qwen-plus")
        self.assertEqual(data["provider"], "qwen")

    def test_status_lists_providers(self):
        data = self.client.get("/api/status").get_json()
        ids = [p["id"] for p in data["providers"]]
        self.assertEqual(ids, ["qwen", "deepseek", "kimi", "zhipu", "openai"])
        for p in data["providers"]:
            self.assertEqual(p["mode"], "demo")
            self.assertFalse(p["configured"])
            self.assertTrue(p["env_key"])
            self.assertTrue(p["engine"])

    def test_status_provider_query(self):
        resp = self.client.get("/api/status?provider=deepseek")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["provider"], "deepseek")
        self.assertEqual(data["model"], "deepseek-chat")
        self.assertEqual(data["mode"], "demo")

    def test_status_invalid_provider(self):
        resp = self.client.get("/api/status?provider=unknown")
        self.assertEqual(resp.status_code, 400)

    def test_chat_empty_question(self):
        resp = self.client.post("/api/chat", json={"question": "  "})
        self.assertEqual(resp.status_code, 400)

    def test_chat_demo(self):
        resp = self.client.post("/api/chat", json={"question": "夏天适合吃什么水果?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("西瓜", data["answer"])
        self.assertEqual(data["mode"], "demo")
        self.assertEqual(data["provider"], "qwen")

    def test_chat_other_provider_demo(self):
        resp = self.client.post(
            "/api/chat",
            json={"question": "夏天适合吃什么水果?", "provider": "kimi"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("西瓜", data["answer"])
        self.assertIn("MOONSHOT_API_KEY", data["answer"])
        self.assertEqual(data["provider"], "kimi")
        self.assertEqual(data["model"], "moonshot-v1-8k")
        self.assertEqual(data["mode"], "demo")

    def test_chat_provider_intro(self):
        for provider, name in (
            ("deepseek", "DeepSeek"),
            ("kimi", "Kimi"),
            ("zhipu", "智谱清言"),
            ("openai", "OpenAI 兼容"),
        ):
            resp = self.client.post(
                "/api/chat",
                json={"question": "用三句话介绍一下你自己", "provider": provider},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(name, resp.get_json()["answer"])

    def test_chat_invalid_provider(self):
        resp = self.client.post(
            "/api/chat",
            json={"question": "你好", "provider": "unknown"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("不支持的模型提供方", resp.get_json()["error"])

    def test_chat_stream(self):
        resp = self.client.post("/api/chat/stream", json={"question": "夏天适合吃什么水果?"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.content_type)
        body = resp.get_data(as_text=True)
        self.assertIn("event: meta", body)
        self.assertIn("event: token", body)
        self.assertIn("event: done", body)
        self.assertIn("西瓜", body)

    def test_chat_stream_other_provider(self):
        resp = self.client.post(
            "/api/chat/stream",
            json={"question": "用三句话介绍 LangChain", "provider": "zhipu"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_data(as_text=True)
        self.assertIn("event: meta", body)
        self.assertIn('"provider": "zhipu"', body)
        self.assertIn("event: done", body)
        tokens = []
        for line in body.splitlines():
            if line.startswith("data: "):
                payload = json.loads(line[len("data: "):])
                if "text" in payload:
                    tokens.append(payload["text"])
        text = "".join(tokens)
        self.assertIn("ChatZhipuAI", text)
        self.assertIn("ZHIPUAI_API_KEY", text)

    def test_chat_stream_empty_question(self):
        resp = self.client.post("/api/chat/stream", json={"question": ""})
        self.assertEqual(resp.status_code, 400)

    def test_chat_stream_invalid_provider(self):
        resp = self.client.post(
            "/api/chat/stream",
            json={"question": "你好", "provider": "unknown"},
        )
        self.assertEqual(resp.status_code, 400)


class LLMTestCase(unittest.TestCase):
    def test_get_provider(self):
        self.assertEqual(llm.get_provider("deepseek").default_model, "deepseek-chat")
        self.assertEqual(llm.get_provider("kimi").default_model, "moonshot-v1-8k")
        self.assertEqual(llm.get_provider("zhipu").default_model, "glm-4-flash")
        self.assertEqual(llm.get_provider().id, "qwen")

    def test_get_provider_invalid(self):
        with self.assertRaises(ValueError):
            llm.get_provider("unknown")

    def test_ask_demo(self):
        answer = llm.ask("夏天适合吃什么水果?", "openai")
        self.assertIn("西瓜", answer)
        self.assertIn("OPENAI_API_KEY", answer)

    def test_list_providers(self):
        providers = llm.list_providers()
        self.assertEqual(len(providers), 5)
        default_flags = [p["id"] for p in providers if p["default"]]
        self.assertEqual(default_flags, ["qwen"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
