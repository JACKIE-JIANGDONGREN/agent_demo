# LangChain × 通义千问 · LLM 应用

对应 B 站教程 [BV11NNAz5EKn](https://www.bilibili.com/video/BV11NNAz5EKn/) 第 12P
《10_Langchain环境搭建_通义模型应用》的配套应用：按教程完成环境配置，通过
`langchain_community.llms.tongyi.Tongyi` 接入通义千问，支持 **invoke** 一次性问答
与 **stream** 流式输出，并扩展为一个带聊天界面的 Web 应用。

![预览](docs/preview.png)

## 功能

- **Web 聊天界面**（Flask + SSE）：打字机式流式输出、Markdown 渲染、停止生成、示例问题
- **命令行版** `cli.py`：`invoke` / `stream` 两种调用方式 + 交互式问答
- **教程同款 Notebook**：`notebooks/01_LLM应用.ipynb`
- **演示模式**：未配置 API-KEY 时自动返回内置示例回答，开箱即可预览界面

## 环境配置（对应视频教程）

```bash
# 1. 创建虚拟环境
conda create -n agent_env python==3.12
conda activate agent_env

# 2. 安装 LangChain 相关包（教程同款版本）
pip install "langchain-community==0.3.27"
pip install dashscope==1.23.7

# 3. 本项目其它依赖
pip install -r requirements.txt
```

注册 API-KEY（以通义为例）：

- 大模型服务平台百炼控制台：<https://bailian.console.aliyun.com/#/home>
- 创建 Key：<https://bailian.console.aliyun.com/?tab=model#/api-key>

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY=sk-xxxx
```

> 不配置 Key 也能启动：应用会自动进入「演示模式」，返回内置示例回答。

## 运行

### Web 应用

```bash
python app.py
# 打开 http://127.0.0.1:5000
```

### 命令行

```bash
python cli.py "夏天适合吃什么水果?"          # invoke 一次性输出
python cli.py -s "用三句话介绍 LangChain"    # stream 流式输出
python cli.py                                 # 交互式问答
```

### Notebook

用 VSCode / Jupyter 打开 `notebooks/01_LLM应用.ipynb`，填入自己的 API-KEY 后运行。

## 教程同款核心代码

`llm.py` 中的接入方式与视频完全一致：

```python
from langchain_community.llms import tongyi

key = 'sk-xxxxxxxx'
llm = tongyi.Tongyi(api_key=key)

# 调用模型使用（一次性）
info = llm.invoke("夏天适合吃什么水果?")
print(info)

# 流式输出
for chunk in llm.stream("夏天适合吃什么水果?"):
    print(chunk, end="", flush=True)
```

## 项目结构

```
agent_demo/
├── app.py                    # Flask Web 应用（/api/chat、/api/chat/stream、/api/status）
├── llm.py                    # LLM 接入层：tongyi.Tongyi 封装 + 演示模式
├── cli.py                    # 命令行版应用
├── templates/index.html      # 聊天界面（原生 HTML/CSS/JS，无外部依赖）
├── notebooks/01_LLM应用.ipynb # 教程同款 Notebook
├── docs/preview.png          # 界面预览截图
├── tests/test_app.py         # 基础功能测试（演示模式）
├── requirements.txt
├── .env.example
└── README.md
```

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/status` | 当前模式（live / demo）、模型名 |
| POST | `/api/chat` | `{"question": "..."}` → 完整回答（invoke） |
| POST | `/api/chat/stream` | `{"question": "..."}` → SSE 事件流（meta / token / error / done） |

## 常见问题

- **`ModuleNotFoundError: No module named 'dashscope'`**：执行 `pip install dashscope==1.23.7` 后重启。
- **`InvalidApiKey` / 401**：检查 `.env` 中的 `DASHSCOPE_API_KEY` 是否正确、是否过期。
- 想切换模型：在 `.env` 中设置 `QWEN_MODEL=qwen-max` 等。

## 测试

```bash
python -m unittest discover -s tests -v
```
