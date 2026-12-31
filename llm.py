"""LLM 接入层：LangChain × 通义千问。

对应视频第 12P《10_Langchain环境搭建_通义模型应用》：

    conda create -n agent_env python==3.12
    pip install "langchain-community==0.3.27"
    pip install dashscope==1.23.7

教程同款核心代码：

    from langchain_community.llms import tongyi

    llm = tongyi.Tongyi(api_key=key)

    # 调用模型使用
    info = llm.invoke("夏天适合吃什么水果?")
    print(info)

未配置 DASHSCOPE_API_KEY 时自动进入「演示模式」，返回内置示例回答，
方便不配置 Key 也能体验界面与流式输出效果。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = "qwen-plus"
DEFAULT_MAX_RETRIES = 2


def get_api_key() -> str:
    """读取百炼（DashScope）API-KEY，也兼容教程里 config 的写法。"""
    return (os.getenv("DASHSCOPE_API_KEY") or "").strip()


def get_model() -> str:
    return (os.getenv("QWEN_MODEL") or DEFAULT_MODEL).strip()


def is_demo_mode() -> bool:
    """没有配置 API-KEY 时进入演示模式。"""
    return not get_api_key()


def _create_llm():
    """创建教程同款的 Tongyi 实例：tongyi.Tongyi(api_key=key)。"""
    # 延迟导入：即使未安装 langchain-community，演示模式也能启动
    from langchain_community.llms import tongyi

    return tongyi.Tongyi(
        api_key=get_api_key(),
        model=get_model(),
        max_retries=int(os.getenv("QWEN_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
    )


def ask(question: str) -> str:
    """一次性调用：对应教程里的 llm.invoke(...)。"""
    if is_demo_mode():
        return _demo_answer(question)

    llm = _create_llm()
    return llm.invoke(question)


def ask_stream(question: str) -> Iterator[str]:
    """流式调用：对应教程里的 llm.stream(...)。"""
    if is_demo_mode():
        yield from _demo_stream(question)
        return

    llm = _create_llm()
    for chunk in llm.stream(question):
        if chunk:
            yield chunk


def friendly_error(exc: Exception) -> str:
    """把底层异常转换成用户能看懂的中文提示。"""
    msg = str(exc)
    lower = msg.lower()

    if "invalidapikey" in lower or "status_code: 401" in lower:
        return "API-KEY 无效或已过期，请到阿里云百炼控制台检查 DASHSCOPE_API_KEY 配置。"
    if "arrearage" in lower or "overdue" in lower:
        return "阿里云百炼账号欠费或额度不足，请到控制台检查账户状态。"
    if "timeout" in lower or "timed out" in lower:
        return "请求通义千问超时，请稍后重试。"
    if "connection" in lower or "max retries" in lower:
        return "无法连接通义千问服务，请检查网络后重试。"
    return f"调用通义千问失败：{msg[:200]}"


# ---------------------------------------------------------------------------
# 演示模式（未配置 DASHSCOPE_API_KEY 时使用）
# ---------------------------------------------------------------------------

def _demo_answer(question: str) -> str:
    q = question.lower()

    if "水果" in question:
        return (
            "夏天适合吃的水果有很多，推荐这几样：\n\n"
            "- **西瓜**：含水量高，清热解暑，是天然的“降温神器”\n"
            "- **甜瓜**：香甜多汁，生津止渴\n"
            "- **葡萄**：酸甜可口，快速补充能量\n"
            "- **桃子**：富含膳食纤维和维生素\n"
            "- **李子**：开胃消食，生津润喉\n\n"
            "---\n"
            "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
        )

    if "langchain" in q:
        return (
            "LangChain 是一个用于构建大语言模型应用的开源框架，核心能力包括：\n\n"
            "1. **模型接入**：用统一接口调用通义千问等不同大模型\n"
            "2. **提示词模板**：把提示词参数化、复用化\n"
            "3. **链式调用**：把多个组件串成一条工作流\n"
            "4. **记忆与工具**：让模型记住上下文、调用外部工具\n\n"
            "本教程同款的接入代码如下：\n\n"
            "```python\n"
            "from langchain_community.llms import tongyi\n\n"
            "key = 'sk-xxxxxxxx'\n"
            "llm = tongyi.Tongyi(api_key=key)\n\n"
            "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
            "print(info)\n"
            "```\n\n"
            "---\n"
            "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
        )

    if "诗" in question:
        return (
            "《夏日湖上》\n\n"
            "湖光潋滟接晴空，\n"
            "十里荷香送晚风。\n"
            "蝉噪绿荫人欲醉，\n"
            "一篙撑入画图中。\n\n"
            "---\n"
            "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
        )

    if "介绍" in question and ("你" in question or "自己" in question):
        return (
            "你好，我是通义千问（Qwen），由阿里云开发的大语言模型。\n\n"
            "在这个应用里，我通过 LangChain 的 `tongyi.Tongyi` 接入：\n\n"
            "- 支持 **invoke** 一次性问答\n"
            "- 支持 **stream** 流式输出\n\n"
            "---\n"
            "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
        )

    return (
        f"这是一条演示模式的示例回答，你问的是：「{question}」\n\n"
        "当前没有检测到 `DASHSCOPE_API_KEY`，所以还没有连接真实的通义千问。\n\n"
        "1. 复制 `.env.example` 为 `.env`\n"
        "2. 填入在阿里云百炼控制台申请的 API-KEY\n"
        "3. 重启应用即可切换为真实模型\n\n"
        "---\n"
        "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
    )


def _demo_stream(question: str) -> Iterator[str]:
    """把示例回答按小块吐出，模拟流式输出效果。"""
    answer = _demo_answer(question)
    delay = float(os.getenv("DEMO_STREAM_DELAY", "0.012"))
    step = 3
    for i in range(0, len(answer), step):
        yield answer[i:i + step]
        if delay > 0:
            time.sleep(delay)
