#!/usr/bin/env python3
"""命令行版 LLM 应用（对应视频 12P 的 Notebook 代码）。

用法：
    python cli.py "夏天适合吃什么水果?"        # invoke 一次性输出
    python cli.py -s "用三句话介绍 LangChain"  # stream 流式输出
    python cli.py                              # 进入交互式问答（exit 退出）
"""

from __future__ import annotations

import argparse
import sys
import time

import llm


def _print_mode_banner() -> None:
    if llm.is_demo_mode():
        print("提示：未配置 DASHSCOPE_API_KEY，当前为演示模式（内置示例回答）。")
    else:
        print(f"已连接通义千问 · 模型 {llm.get_model()}")


def run_once(question: str, stream: bool) -> int:
    t0 = time.time()
    try:
        if stream:
            for chunk in llm.ask_stream(question):
                print(chunk, end="", flush=True)
            print()
        else:
            print(llm.ask(question))
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] {llm.friendly_error(exc)}", file=sys.stderr)
        return 1
    print(f"\n（用时 {time.time() - t0:.2f}s）")
    return 0


def interactive(stream: bool) -> int:
    _print_mode_banner()
    print("输入问题开始对话，输入 exit 或 Ctrl+C 退出。")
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
        print("\n通义千问 > ", end="", flush=True)
        try:
            if stream:
                for chunk in llm.ask_stream(question):
                    print(chunk, end="", flush=True)
                print()
            else:
                print(llm.ask(question))
        except KeyboardInterrupt:
            print("\n（已停止本次回答）")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[错误] {llm.friendly_error(exc)}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LangChain × 通义千问 命令行问答（视频 12P 教程配套应用）"
    )
    parser.add_argument("question", nargs="*", help="要问模型的问题；不填则进入交互式问答")
    parser.add_argument("-s", "--stream", action="store_true", help="流式输出（对应 llm.stream）")
    args = parser.parse_args()

    if args.question:
        return run_once(" ".join(args.question), args.stream)

    if not sys.stdin.isatty():
        parser.print_help()
        return 0
    return interactive(args.stream)


if __name__ == "__main__":
    raise SystemExit(main())
