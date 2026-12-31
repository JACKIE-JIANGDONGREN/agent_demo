# LangChain × 多模型 · LLM 应用

对应 B 站教程 [BV11NNAz5EKn](https://www.bilibili.com/video/BV11NNAz5EKn/) 的配套项目，已集成两节内容：

- 第 12P《10_Langchain环境搭建_通义模型应用》：通过 `langchain_community.llms.tongyi.Tongyi` 接入通义千问，支持 **invoke** 一次性问答与 **stream** 流式输出。
- 第 13P《11_Langchain环境搭建_其它模型应用》：用 LangChain 接入其它主流大模型——DeepSeek、Kimi（Moonshot）、智谱清言，以及通用的 OpenAI 兼容接口。

在此基础上扩展为一个带聊天界面的 Web 应用，可在页面右上角随时切换模型。

![预览](docs/preview.png)

## 支持的模型

| 提供方 | id | LangChain 接入类 | 环境变量（API-KEY） | 默认模型 |
| --- | --- | --- | --- | --- |
| 通义千问 | `qwen` | `langchain_community.llms.tongyi.Tongyi` | `DASHSCOPE_API_KEY` | `qwen-plus` |
| DeepSeek | `deepseek` | `langchain_deepseek.ChatDeepSeek` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| Kimi（Moonshot） | `kimi` | `langchain_community.chat_models.MoonshotChat` | `MOONSHOT_API_KEY` | `moonshot-v1-8k` |
| 智谱清言 | `zhipu` | `langchain_community.chat_models.ChatZhipuAI` | `ZHIPUAI_API_KEY` | `glm-4-flash` |
| OpenAI 兼容接口 | `openai` | `langchain_openai.ChatOpenAI` | `OPENAI_API_KEY` | `gpt-4o-mini` |

> 未配置某家的 API-KEY 时，该模型自动进入「演示模式」，返回内置示例回答；配置后重启即为真实调用。

## 功能

- **Web 聊天界面**（Flask + SSE）：打字机式流式输出、Markdown 渲染、停止生成、示例问题、**模型提供方切换**
- **命令行版** `cli.py`：`invoke` / `stream` 两种调用方式、`-p` 切换模型、交互式问答
- **教程同款 Notebook**：
  - `notebooks/01_LLM应用.ipynb`（12P：通义千问）
  - `notebooks/02_其它模型应用.ipynb`（13P：DeepSeek / Kimi / 智谱 / OpenAI 兼容）
- **演示模式**：任意模型未配置 API-KEY 时自动返回内置示例回答

## 环境配置

```bash
# 1. 创建虚拟环境
conda create -n agent_env python==3.12
conda activate agent_env

# 2. 安装教程同款依赖
pip install "langchain-community==0.3.27"
pip install dashscope==1.23.7                  # 12P 通义千问
pip install langchain-openai==0.3.35           # 13P Kimi / OpenAI 兼容
pip install langchain-deepseek==0.1.4          # 13P DeepSeek
pip install zhipuai==2.1.5.20250825            # 13P 智谱清言

# 3. 本项目其它依赖
pip install -r requirements.txt
```

申请 API-KEY：

| 提供方 | 控制台 |
| --- | --- |
| 通义千问（百炼） | <https://bailian.console.aliyun.com/?tab=model#/api-key> |
| DeepSeek | <https://platform.deepseek.com/api_keys> |
| Kimi（Moonshot） | <https://platform.moonshot.cn/console/api-keys> |
| 智谱清言 | <https://open.bigmodel.cn/usercenter/apikeys> |
| OpenAI | <https://platform.openai.com/api-keys> |

```bash
cp .env.example .env
# 编辑 .env：
#   LLM_PROVIDER=qwen              # 默认模型：qwen / deepseek / kimi / zhipu / openai
#   DASHSCOPE_API_KEY=sk-xxxx      # 通义千问
#   DEEPSEEK_API_KEY=sk-xxxx       # DeepSeek
#   MOONSHOT_API_KEY=sk-xxxx       # Kimi
#   ZHIPUAI_API_KEY=xxxx.xxxx      # 智谱清言
#   OPENAI_API_KEY=sk-xxxx         # OpenAI 兼容接口
```

> 只配置其中一家即可使用；未配置的模型在页面中显示为「演示」。

## 运行

### Web 应用

```bash
python app.py
# 打开 http://127.0.0.1:5000，右上角下拉框可切换模型提供方
```

### 命令行

```bash
python cli.py "夏天适合吃什么水果?"                    # 默认模型 invoke 输出
python cli.py -s "用三句话介绍 LangChain"              # stream 流式输出
python cli.py -p deepseek "用三句话介绍一下你自己"      # 指定模型提供方
python cli.py -l                                      # 查看支持的模型提供方
python cli.py -p kimi                                 # 进入指定模型的交互式问答
```

交互式问答中也可输入 `/provider deepseek` 随时切换模型，`/provider list` 查看列表。

### Notebook

用 VSCode / Jupyter 打开：

- `notebooks/01_LLM应用.ipynb`：通义千问（12P）
- `notebooks/02_其它模型应用.ipynb`：DeepSeek / Kimi / 智谱 / OpenAI 兼容接口（13P）

## 教程同款核心代码

13P 其它模型接入（详见 `notebooks/02_其它模型应用.ipynb`）：

```python
# DeepSeek
from langchain_deepseek import ChatDeepSeek
llm = ChatDeepSeek(api_key=key, model="deepseek-chat")
print(llm.invoke("夏天适合吃什么水果?").content)

# Kimi（Moonshot）
from langchain_community.chat_models import MoonshotChat
llm = MoonshotChat(api_key=key, model="moonshot-v1-8k")

# 智谱清言
from langchain_community.chat_models import ChatZhipuAI
llm = ChatZhipuAI(api_key=key, model="glm-4-flash")

# 通用 OpenAI 兼容接口（换 base_url 即可接不同平台）
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="https://api.deepseek.com/v1", api_key=key, model="deepseek-chat")
```

项目里由 `llm.py` 统一封装：`ask(question, provider)` 对应 `invoke`，`ask_stream(question, provider)` 对应 `stream`，ChatModel 返回的消息对象会自动取出 `content`。

## 项目结构

```
agent_demo/
├── app.py                    # Flask Web 应用（/api/status、/api/chat、/api/chat/stream）
├── llm.py                    # 多模型接入层：5 家提供方注册表 + 演示模式
├── cli.py                    # 命令行版应用
├── templates/index.html      # 聊天界面（原生 HTML/CSS/JS，无外部依赖）
├── notebooks/
│   ├── 01_LLM应用.ipynb      # 12P 教程同款 Notebook（通义千问）
│   └── 02_其它模型应用.ipynb  # 13P 教程同款 Notebook（其它模型）
├── docs/preview.png          # 界面预览截图
├── tests/test_app.py         # 功能测试（演示模式）
├── requirements.txt
├── .env.example
└── README.md
```

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/status` | 当前模式、默认模型及全部可选提供方列表；可带 `?provider=deepseek` |
| POST | `/api/chat` | `{"question": "...", "provider": "qwen"}` → 完整回答（invoke） |
| POST | `/api/chat/stream` | 同上 → SSE 事件流（meta / token / error / done） |

`provider` 可省略，默认读取 `.env` 的 `LLM_PROVIDER`（未设置时为 `qwen`）；传入不支持的 id 返回 400。

## 常见问题

- **`ModuleNotFoundError: No module named 'dashscope'`**：执行 `pip install dashscope==1.23.7` 后重启。
- **`ModuleNotFoundError: No module named 'langchain_deepseek'` / `'langchain_openai'` / `'zhipuai'`**：按上面的「环境配置」安装对应 13P 依赖。
- **`InvalidApiKey` / 401**：检查 `.env` 中对应提供方的 API-KEY 是否正确、是否过期。
- 想换默认模型：在 `.env` 中设置 `LLM_PROVIDER=deepseek`；想换具体模型名：设置对应的 `*_MODEL` 变量。

## 测试

```bash
python -m unittest discover -s tests -v
```
