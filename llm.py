"""LLM 接入层：LangChain × 多模型。

对应视频：
- 第 12P《10_Langchain环境搭建_通义模型应用》：通义千问（tongyi.Tongyi）
- 第 13P《11_Langchain环境搭建_其它模型应用》：其它模型接入
    - DeepSeek：langchain_deepseek.ChatDeepSeek
    - Kimi（Moonshot）：langchain_community.chat_models.MoonshotChat
    - 智谱清言：langchain_community.chat_models.ChatZhipuAI
    - OpenAI 兼容接口：langchain_openai.ChatOpenAI
      （可接 OpenAI、DeepSeek、Kimi、智谱或任意自建兼容服务）

通过 .env 中的 LLM_PROVIDER 选择默认模型，也可以在 Web 界面 / CLI 中切换。
对应模型的 API-KEY 未配置时自动进入「演示模式」，返回内置示例回答。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_PROVIDER = "qwen"
DEFAULT_MODEL = "qwen-plus"
DEFAULT_MAX_RETRIES = 2


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    vendor: str
    env_key: str
    model_env: str
    default_model: str
    engine: str
    console_url: str
    install: str
    base_url_env: str | None = None
    default_base_url: str | None = None


PROVIDERS: dict[str, Provider] = {
    "qwen": Provider(
        id="qwen",
        name="通义千问",
        vendor="阿里云百炼",
        env_key="DASHSCOPE_API_KEY",
        model_env="QWEN_MODEL",
        default_model=DEFAULT_MODEL,
        engine="langchain_community.llms.tongyi.Tongyi",
        console_url="https://bailian.console.aliyun.com/?tab=model#/api-key",
        install="pip install dashscope==1.23.7",
    ),
    "deepseek": Provider(
        id="deepseek",
        name="DeepSeek",
        vendor="深度求索",
        env_key="DEEPSEEK_API_KEY",
        model_env="DEEPSEEK_MODEL",
        default_model="deepseek-chat",
        engine="langchain_deepseek.ChatDeepSeek",
        console_url="https://platform.deepseek.com/api_keys",
        install="pip install langchain-deepseek==0.1.4",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com/v1",
    ),
    "kimi": Provider(
        id="kimi",
        name="Kimi",
        vendor="月之暗面 Moonshot",
        env_key="MOONSHOT_API_KEY",
        model_env="MOONSHOT_MODEL",
        default_model="moonshot-v1-8k",
        engine="langchain_community.chat_models.MoonshotChat",
        console_url="https://platform.moonshot.cn/console/api-keys",
        install="pip install langchain-openai==0.3.35",
    ),
    "zhipu": Provider(
        id="zhipu",
        name="智谱清言",
        vendor="智谱 AI",
        env_key="ZHIPUAI_API_KEY",
        model_env="ZHIPU_MODEL",
        default_model="glm-4-flash",
        engine="langchain_community.chat_models.ChatZhipuAI",
        console_url="https://open.bigmodel.cn/usercenter/apikeys",
        install="pip install zhipuai==2.1.5.20250825",
    ),
    "openai": Provider(
        id="openai",
        name="OpenAI 兼容",
        vendor="自定义兼容接口",
        env_key="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        default_model="gpt-4o-mini",
        engine="langchain_openai.ChatOpenAI",
        console_url="https://platform.openai.com/api-keys",
        install="pip install langchain-openai==0.3.35",
        base_url_env="OPENAI_BASE_URL",
        default_base_url="https://api.openai.com/v1",
    ),
}


def get_default_provider() -> str:
    value = (os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    return value if value in PROVIDERS else DEFAULT_PROVIDER


def get_provider(provider_id: str | None = None) -> Provider:
    key = (provider_id or get_default_provider()).strip().lower()
    if key not in PROVIDERS:
        available = " / ".join(PROVIDERS)
        raise ValueError(f"不支持的模型提供方：{provider_id}（可选：{available}）")
    return PROVIDERS[key]


def get_api_key(provider_id: str | None = None) -> str:
    """读取对应模型提供方的 API-KEY，也兼容教程里直接写 key 的写法。"""
    return (os.getenv(get_provider(provider_id).env_key) or "").strip()


def get_model(provider_id: str | None = None) -> str:
    p = get_provider(provider_id)
    return (os.getenv(p.model_env) or p.default_model).strip()


def get_base_url(provider_id: str | None = None) -> str:
    p = get_provider(provider_id)
    if not p.base_url_env:
        return ""
    return (os.getenv(p.base_url_env) or p.default_base_url or "").strip()


def is_demo_mode(provider_id: str | None = None) -> bool:
    """没有配置对应 API-KEY 时进入演示模式。"""
    return not get_api_key(provider_id)


def provider_status(provider_id: str | None = None) -> dict:
    p = get_provider(provider_id)
    demo = is_demo_mode(p.id)
    return {
        "id": p.id,
        "name": p.name,
        "vendor": p.vendor,
        "model": get_model(p.id),
        "configured": not demo,
        "mode": "demo" if demo else "live",
        "env_key": p.env_key,
        "model_env": p.model_env,
        "default_model": p.default_model,
        "base_url": get_base_url(p.id),
        "engine": p.engine,
        "console_url": p.console_url,
        "install": p.install,
        "default": p.id == get_default_provider(),
    }


def list_providers() -> list[dict]:
    return [provider_status(pid) for pid in PROVIDERS]


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


def _extract_text(chunk) -> str:
    """LLM 返回 str，ChatModel 返回 AIMessage / AIMessageChunk，统一取出文本。"""
    if hasattr(chunk, "content"):
        return _content_to_text(chunk.content)
    return _content_to_text(chunk)


def _create_llm(p: Provider):
    """按提供方创建对应的 LangChain 模型实例。"""
    # 延迟导入：即使未安装某些模型包，演示模式和其它提供方仍可使用
    if p.id == "qwen":
        from langchain_community.llms import tongyi

        return tongyi.Tongyi(
            api_key=get_api_key(p.id),
            model=get_model(p.id),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        )

    if p.id == "deepseek":
        from langchain_deepseek import ChatDeepSeek

        kwargs = {
            "api_key": get_api_key(p.id),
            "model": get_model(p.id),
            "max_retries": int(os.getenv("LLM_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        }
        if (os.getenv(p.base_url_env or "") or "").strip():
            kwargs["api_base"] = get_base_url(p.id)
        return ChatDeepSeek(**kwargs)

    if p.id == "kimi":
        from langchain_community.chat_models import MoonshotChat

        return MoonshotChat(api_key=get_api_key(p.id), model=get_model(p.id))

    if p.id == "zhipu":
        from langchain_community.chat_models import ChatZhipuAI

        return ChatZhipuAI(api_key=get_api_key(p.id), model=get_model(p.id))

    if p.id == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=get_api_key(p.id),
            model=get_model(p.id),
            base_url=get_base_url(p.id),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        )

    raise ValueError(f"不支持的模型提供方：{p.id}")


def ask(question: str, provider: str | None = None) -> str:
    """一次性调用：对应教程里的 llm.invoke(...)。"""
    p = get_provider(provider)
    if is_demo_mode(p.id):
        return _demo_answer(question, p)

    result = _create_llm(p).invoke(question)
    return _extract_text(result)


def ask_stream(question: str, provider: str | None = None) -> Iterator[str]:
    """流式调用：对应教程里的 llm.stream(...)。"""
    p = get_provider(provider)
    if is_demo_mode(p.id):
        yield from _demo_stream(question, p)
        return

    for chunk in _create_llm(p).stream(question):
        text = _extract_text(chunk)
        if text:
            yield text


def friendly_error(exc: Exception, provider: str | None = None) -> str:
    """把底层异常转换成用户能看懂的中文提示。"""
    p = PROVIDERS.get((provider or "").strip().lower()) or PROVIDERS[get_default_provider()]
    name = p.name
    env_key = p.env_key
    msg = str(exc)
    lower = msg.lower()

    if (
        "invalidapikey" in lower
        or "invalid_api_key" in lower
        or "incorrect api key" in lower
        or "status_code: 401" in lower
        or "error code: 401" in lower
        or "authentication" in lower
    ):
        return f"API-KEY 无效或已过期，请检查 .env 中的 {env_key} 配置。"
    if "arrearage" in lower or "overdue" in lower or "insufficient" in lower or "balance" in lower:
        return f"{name} 账号欠费或额度不足，请到控制台检查账户状态。"
    if "timeout" in lower or "timed out" in lower:
        return f"请求{name}超时，请稍后重试。"
    if "connection" in lower or "max retries" in lower:
        return f"无法连接{name}服务，请检查网络后重试。"
    return f"调用{name}失败：{msg[:200]}"


# ---------------------------------------------------------------------------
# 演示模式（未配置对应 API-KEY 时使用）
# ---------------------------------------------------------------------------

def _demo_tail(p: Provider) -> str:
    return (
        "\n\n---\n"
        f"*演示模式：以上为内置示例回答。配置 {p.env_key} 后，将由{p.name}实时生成。*"
    )


def _tutorial_snippet(p: Provider) -> str:
    if p.id == "deepseek":
        return (
            "```python\n"
            "from langchain_deepseek import ChatDeepSeek\n\n"
            "llm = ChatDeepSeek(api_key=key)\n\n"
            "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
            "print(info.content)\n"
            "```"
        )
    if p.id == "kimi":
        return (
            "```python\n"
            "from langchain_community.chat_models import MoonshotChat\n\n"
            "llm = MoonshotChat(api_key=key)\n\n"
            "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
            "print(info.content)\n"
            "```"
        )
    if p.id == "zhipu":
        return (
            "```python\n"
            "from langchain_community.chat_models import ChatZhipuAI\n\n"
            "llm = ChatZhipuAI(api_key=key)\n\n"
            "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
            "print(info.content)\n"
            "```"
        )
    if p.id == "openai":
        return (
            "```python\n"
            "from langchain_openai import ChatOpenAI\n\n"
            "llm = ChatOpenAI(api_key=key, base_url=base_url, model=model)\n\n"
            "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
            "print(info.content)\n"
            "```"
        )
    return (
        "```python\n"
        "from langchain_community.llms import tongyi\n\n"
        "key = 'sk-xxxxxxxx'\n"
        "llm = tongyi.Tongyi(api_key=key)\n\n"
        "info = llm.invoke(\"夏天适合吃什么水果?\")\n"
        "print(info)\n"
        "```"
    )


def _demo_answer(question: str, p: Provider) -> str:
    q = question.lower()
    tail = _demo_tail(p)

    if "水果" in question:
        return (
            "夏天适合吃的水果有很多，推荐这几样：\n\n"
            "- **西瓜**：含水量高，清热解暑，是天然的“降温神器”\n"
            "- **甜瓜**：香甜多汁，生津止渴\n"
            "- **葡萄**：酸甜可口，快速补充能量\n"
            "- **桃子**：富含膳食纤维和维生素\n"
            "- **李子**：开胃消食，生津润喉"
            + tail
        )

    if "langchain" in q:
        body = (
            "LangChain 是一个用于构建大语言模型应用的开源框架，核心能力包括：\n\n"
            "1. **模型接入**：用统一接口调用通义千问等不同大模型\n"
            "2. **提示词模板**：把提示词参数化、复用化\n"
            "3. **链式调用**：把多个组件串成一条工作流\n"
            "4. **记忆与工具**：让模型记住上下文、调用外部工具\n\n"
            f"通过 `{p.engine}` 接入{p.name}的代码如下：\n\n"
        )
        return body + _tutorial_snippet(p) + tail

    if "诗" in question:
        return (
            "《夏日湖上》\n\n"
            "湖光潋滟接晴空，\n"
            "十里荷香送晚风。\n"
            "蝉噪绿荫人欲醉，\n"
            "一篙撑入画图中。"
            + tail
        )

    if "介绍" in question and ("你" in question or "自己" in question):
        return (
            f"你好，我是{p.name}（{p.vendor}）。\n\n"
            f"在这个应用里，我通过 LangChain 的 `{p.engine}` 接入：\n\n"
            "- 支持 **invoke** 一次性问答\n"
            "- 支持 **stream** 流式输出"
            + tail
        )

    return (
        f"这是一条演示模式的示例回答，你问的是：「{question}」\n\n"
        f"当前没有检测到 `{p.env_key}`，所以还没有连接真实的{p.name}。\n\n"
        "1. 复制 `.env.example` 为 `.env`\n"
        f"2. 填入在 {p.vendor} 控制台申请的 API-KEY（{p.console_url}）\n"
        "3. 重启应用即可切换为真实模型"
        + tail
    )


def _demo_stream(question: str, p: Provider) -> Iterator[str]:
    """把示例回答按小块吐出，模拟流式输出效果。"""
    answer = _demo_answer(question, p)
    delay = float(os.getenv("DEMO_STREAM_DELAY", "0.012"))
    step = 3
    for i in range(0, len(answer), step):
        yield answer[i:i + step]
        if delay > 0:
            time.sleep(delay)
