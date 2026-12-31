#!/usr/bin/env python3
"""命令行版 LLM 应用（对应视频 12P / 13P 的 Notebook 代码）。

用法：
    python cli.py "夏天适合吃什么水果?"                    # invoke 一次性输出（默认模型）
    python cli.py -s "用三句话介绍 LangChain"              # stream 流式输出
    python cli.py -p deepseek "用三句话介绍一下你自己"      # 指定模型提供方
    python cli.py -l                                      # 查看支持的模型提供方
    python cli.py                                         # 进入交互式问答（exit 退出）
"""

from __future__ import annotations

import argparse
import sys
import time

import llm


def _print_mode_banner(provider: str) -> None:
    status = llm.provider_status(provider)
    if status["mode"] == "demo":
        print(f"提示：未配置 {status['env_key']}，{status['name']} 当前为演示模式（内置示例回答）。")
    else:
        print(f"已连接{status['name']} · 模型 {status['model']}")


def _print_providers() -> None:
    default_id = llm.get_default_provider()
    print("支持的模型提供方：")
    for p in llm.list_providers():
        mark = "*" if p["id"] == default_id else " "
        state = "已配置" if p["configured"] else f"演示模式（未配置 {p['env_key']}）"
        print(f" {mark} {p['id']:<9} {p['name']:<8} {p['model']:<16} {state}")
    print("\n带 * 为默认提供方，可通过 .env 的 LLM_PROVIDER 或 -p/--provider 切换。")


def run_once(question: str, stream: bool, provider: str | None = None) -> int:
    t0 = time.time()
    status = llm.provider_status(provider)
    try:
        if stream:
            for chunk in llm.ask_stream(question, provider):
                print(chunk, end="", flush=True)
            print()
        else:
            print(llm.ask(question, provider))
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] {llm.friendly_error(exc, provider)}", file=sys.stderr)
        return 1
    print(f"\n（{status['name']} · {status['model']} · 用时 {time.time() - t0:.2f}s）")
    return 0


def interactive(stream: bool, provider: str | None = None) -> int:
    current = llm.get_provider(provider).id
    _print_mode_banner(current)
    print("输入问题开始对话，输入 exit 退出；输入 /provider <id> 可切换模型（/provider list 查看列表）。")
    while True:
        try:
            question = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            return 0
        if question.lower().startswith("/provider"):
            parts = question.split()
            target = parts[1] if len(parts) > 1 else "list"
            if target == "list":
                _print_providers()
                continue
            try:
                current = llm.get_provider(target).id
            except ValueError as exc:
                print(f"[错误] {exc}")
                continue
            _print_mode_banner(current)
            continue

        status = llm.provider_status(current)
        print(f"\n{status['name']} > ", end="", flush=True)
        try:
            if stream:
                for chunk in llm.ask_stream(question, current):
                    print(chunk, end="", flush=True)
                print()
            else:
                print(llm.ask(question, current))
        except KeyboardInterrupt:
            print("\n（已停止本次回答）")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[错误] {llm.friendly_error(exc, current)}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LangChain × 多模型 命令行问答（视频 12P / 13P 教程配套应用）"
    )
    parser.add_argument("question", nargs="*", help="要问模型的问题；不填则进入交互式问答")
    parser.add_argument("-s", "--stream", action="store_true", help="流式输出（对应 llm.stream）")
    parser.add_argument(
        "-p",
        "--provider",
        choices=list(llm.PROVIDERS),
        help="模型提供方（默认读取 .env 的 LLM_PROVIDER，未设置时为 qwen）",
    )
    parser.add_argument("-l", "--list", action="store_true", help="列出支持的模型提供方")
    args = parser.parse_args()

    if args.list:
        _print_providers()
        return 0

    if args.question:
        return run_once(" ".join(args.question), args.stream, args.provider)

    if not sys.stdin.isatty():
        parser.print_help()
        return 0
    return interactive(args.stream, args.provider)


if __name__ == "__main__":
    raise SystemExit(main())
