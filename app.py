"""Web 应用入口：LangChain × 多模型。

基于视频 12P《10_Langchain环境搭建_通义模型应用》与 13P
《11_Langchain环境搭建_其它模型应用》的教程代码，扩展为一个带聊天界面、
支持多模型切换、invoke 与 stream（SSE 流式输出）的完整小应用。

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


def _parse_request():
    """解析请求体，返回 (question, provider_id, error_response)。"""
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or "").strip()

    if not question:
        return None, None, (jsonify({"error": "问题不能为空。"}), 400)
    if len(question) > MAX_QUESTION_LENGTH:
        return None, None, (
            jsonify({"error": f"问题太长了，请控制在 {MAX_QUESTION_LENGTH} 字以内。"}),
            400,
        )

    try:
        provider = llm.get_provider(data.get("provider")).id
    except ValueError as exc:
        return None, None, (jsonify({"error": str(exc)}), 400)
    return question, provider, None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    try:
        current = llm.provider_status(request.args.get("provider"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(
        {
            "mode": current["mode"],
            "configured": current["configured"],
            "model": current["model"],
            "engine": current["engine"],
            "provider": current["id"],
            "providers": llm.list_providers(),
        }
    )


@app.post("/api/chat")
def api_chat():
    """一次性返回完整回答：对应教程里的 llm.invoke(...)。"""
    question, provider, err = _parse_request()
    if err:
        return err

    t0 = time.time()
    try:
        answer = llm.ask(question, provider)
    except Exception as exc:  # noqa: BLE001 - 统一转成友好提示返回给前端
        app.logger.exception("invoke failed")
        status = llm.provider_status(provider)
        return (
            jsonify(
                {
                    "error": llm.friendly_error(exc, provider),
                    "mode": status["mode"],
                    "provider": provider,
                }
            ),
            502,
        )

    status = llm.provider_status(provider)
    return jsonify(
        {
            "answer": answer,
            "mode": status["mode"],
            "model": status["model"],
            "provider": provider,
            "name": status["name"],
            "elapsed": round(time.time() - t0, 2),
        }
    )


@app.post("/api/chat/stream")
def api_chat_stream():
    """SSE 流式返回：对应教程里的 llm.stream(...)。"""
    question, provider, err = _parse_request()
    if err:
        return err

    def generate():
        t0 = time.time()
        status = llm.provider_status(provider)
        yield _sse(
            "meta",
            {
                "mode": status["mode"],
                "model": status["model"],
                "provider": provider,
                "name": status["name"],
            },
        )
        try:
            for chunk in llm.ask_stream(question, provider):
                yield _sse("token", {"text": chunk})
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("stream failed")
            yield _sse("error", {"message": llm.friendly_error(exc, provider)})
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
    current = llm.provider_status()
    mode = (
        f"演示模式（未配置 {current['env_key']}）"
        if current["mode"] == "demo"
        else f"{current['name']} · {current['model']}"
    )
    print("=" * 60)
    print("  LangChain × 多模型 · LLM 应用")
    print(f"  当前模式: {mode}")
    print(f"  可选模型: {' / '.join(p['name'] for p in llm.list_providers())}")
    print(f"  访问地址: http://{host}:{port}")
    print("=" * 60)
    app.run(host=host, port=port, debug=debug, threaded=True)
