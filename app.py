"""Web 应用入口：LangChain × 通义千问。

基于视频 12P《10_Langchain环境搭建_通义模型应用》的教程代码，扩展为一个
带聊天界面、支持 invoke 与 stream（SSE 流式输出）的完整小应用。

启动：
    python app.py
默认访问 http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
import time

from flask import Flask, Response, jsonify, render_template, request

import llm

app = Flask(__name__)
app.json.ensure_ascii = False

MAX_QUESTION_LENGTH = 4000


def _sse(event: str, data: dict) -> str:
    """构造一条 Server-Sent Events 消息。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    demo = llm.is_demo_mode()
    return jsonify(
        {
            "mode": "demo" if demo else "live",
            "configured": not demo,
            "model": llm.get_model(),
            "engine": "langchain_community.llms.tongyi.Tongyi",
        }
    )


@app.post("/api/chat")
def api_chat():
    """一次性返回完整回答：对应教程里的 llm.invoke(...)。"""
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "问题不能为空。"}), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify({"error": f"问题太长了，请控制在 {MAX_QUESTION_LENGTH} 字以内。"}), 400

    t0 = time.time()
    try:
        answer = llm.ask(question)
    except Exception as exc:  # noqa: BLE001 - 统一转成友好提示返回给前端
        app.logger.exception("invoke failed")
        return (
            jsonify(
                {
                    "error": llm.friendly_error(exc),
                    "mode": "demo" if llm.is_demo_mode() else "live",
                }
            ),
            502,
        )

    return jsonify(
        {
            "answer": answer,
            "mode": "demo" if llm.is_demo_mode() else "live",
            "model": llm.get_model(),
            "elapsed": round(time.time() - t0, 2),
        }
    )


@app.post("/api/chat/stream")
def api_chat_stream():
    """SSE 流式返回：对应教程里的 llm.stream(...)。"""
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "问题不能为空。"}), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify({"error": f"问题太长了，请控制在 {MAX_QUESTION_LENGTH} 字以内。"}), 400

    def generate():
        t0 = time.time()
        yield _sse(
            "meta",
            {
                "mode": "demo" if llm.is_demo_mode() else "live",
                "model": llm.get_model(),
            },
        )
        try:
            for chunk in llm.ask_stream(question):
                yield _sse("token", {"text": chunk})
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("stream failed")
            yield _sse("error", {"message": llm.friendly_error(exc)})
            return
        yield _sse("done", {"elapsed": round(time.time() - t0, 2)})

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    mode = "演示模式（未配置 DASHSCOPE_API_KEY）" if llm.is_demo_mode() else f"通义千问 · {llm.get_model()}"
    print("=" * 60)
    print("  LangChain × 通义千问 · LLM 应用")
    print(f"  当前模式: {mode}")
    print(f"  访问地址: http://{host}:{port}")
    print("=" * 60)
    app.run(host=host, port=port, debug=debug, threaded=True)
