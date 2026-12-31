// 通义千问（DashScope）代理：对应本地版 llm.py 的 invoke / stream。
// 站点未配置 DASHSCOPE_API_KEY 时退回内置示例回答（演示模式）。

const UPSTREAM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions";
const DEFAULT_MODEL = "qwen-plus";
const MAX_QUESTION_LENGTH = 4000;
const MAX_TOKENS = 1024;
const UPSTREAM_TIMEOUT_MS = 60_000;
const MAX_BODY_BYTES = 16 * 1024;
const RATE_LIMIT_MAX = 12;
const RATE_LIMIT_WINDOW_MS = 60_000;
const DEMO_STREAM_DELAY_MS = 10;

const encoder = new TextEncoder();

type DenoLike = { env?: { get(name: string): string | undefined } };

function readEnv(name: string): string {
  const deno = (globalThis as { Deno?: DenoLike }).Deno;
  return (deno?.env?.get(name) ?? "").trim();
}

function getApiKey(): string {
  return readEnv("DASHSCOPE_API_KEY");
}

function getModel(): string {
  return readEnv("QWEN_MODEL") || DEFAULT_MODEL;
}

function isDemoMode(): boolean {
  return !getApiKey();
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function sse(event: string, data: unknown): Uint8Array {
  return encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function secondsSince(t0: number): number {
  return Math.round((Date.now() - t0) / 10) / 100;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// 尽力而为的内存限流：边缘实例重启后计数会清零，只用于挡住明显的滥用。
const hitLog = new Map<string, number[]>();

function clientKey(request: Request): string {
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) return forwarded.split(",")[0].trim();
  return (
    request.headers.get("x-real-ip") ||
    request.headers.get("cf-connecting-ip") ||
    request.headers.get("x-client-ip") ||
    "unknown"
  );
}

function isRateLimited(request: Request): boolean {
  const now = Date.now();
  const key = clientKey(request);
  const recent = (hitLog.get(key) ?? []).filter((t) => now - t < RATE_LIMIT_WINDOW_MS);
  if (recent.length >= RATE_LIMIT_MAX) {
    hitLog.set(key, recent);
    return true;
  }
  recent.push(now);
  hitLog.set(key, recent);
  if (hitLog.size > 2000) {
    for (const [k, v] of hitLog) {
      if (!v.some((t) => now - t < RATE_LIMIT_WINDOW_MS)) hitLog.delete(k);
    }
  }
  return false;
}

type QuestionResult = { question: string } | { error: string; status: number };

async function readQuestion(request: Request): Promise<QuestionResult> {
  const length = Number(request.headers.get("content-length") ?? "0");
  if (Number.isFinite(length) && length > MAX_BODY_BYTES) {
    return { error: "请求内容过大。", status: 413 };
  }
  let data: unknown;
  try {
    data = await request.json();
  } catch {
    return { error: "请求格式不正确。", status: 400 };
  }
  const raw = data && typeof data === "object" ? (data as Record<string, unknown>).question : undefined;
  const question = typeof raw === "string" ? raw.trim() : "";
  if (!question) return { error: "问题不能为空。", status: 400 };
  if (question.length > MAX_QUESTION_LENGTH) {
    return { error: `问题太长了，请控制在 ${MAX_QUESTION_LENGTH} 字以内。`, status: 400 };
  }
  return { question };
}

function friendlyError(status: number, code: string, message: string): string {
  const lower = `${code} ${message}`.toLowerCase();
  if (status === 401 || lower.includes("invalidapikey") || lower.includes("invalid_api_key")) {
    return "API-KEY 无效或已过期，请到阿里云百炼控制台检查站点配置的 DASHSCOPE_API_KEY。";
  }
  if (lower.includes("arrearage") || lower.includes("overdue") || lower.includes("insufficient")) {
    return "阿里云百炼账号欠费或额度不足，请到控制台检查账户状态。";
  }
  if (lower.includes("data_inspection_failed") || lower.includes("inappropriate")) {
    return "问题或回答未通过内容安全审核，请换一种问法。";
  }
  if (status === 429) return "当前访问较多，请稍后再试。";
  return "调用通义千问失败，请稍后重试。";
}

function errorName(err: unknown): string {
  if (err && typeof err === "object" && "name" in err) return String((err as { name: unknown }).name);
  return "unknown";
}

async function upstreamFailure(resp: Response): Promise<string> {
  let code = "";
  let message = "";
  try {
    const body = (await resp.json()) as { error?: { code?: string; message?: string } };
    code = body?.error?.code ?? "";
    message = body?.error?.message ?? "";
  } catch {
    // 上游返回的不是 JSON 错误体，统一按状态码处理。
  }
  console.error(`dashscope error status=${resp.status} code=${code}`);
  return friendlyError(resp.status, code, message);
}

type UpstreamCall = {
  question: string;
  stream: boolean;
  signal: AbortSignal;
};

function callUpstream({ question, stream, signal }: UpstreamCall): Promise<Response> {
  return fetch(UPSTREAM_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${getApiKey()}`,
    },
    body: JSON.stringify({
      model: getModel(),
      messages: [{ role: "user", content: question }],
      max_tokens: MAX_TOKENS,
      stream,
    }),
    signal,
  });
}

function createAbort(request: Request): { signal: AbortSignal; timedOut: () => boolean; release: () => void } {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, UPSTREAM_TIMEOUT_MS);
  const onAbort = () => controller.abort();
  if (request.signal) {
    if (request.signal.aborted) controller.abort();
    else request.signal.addEventListener("abort", onAbort);
  }
  return {
    signal: controller.signal,
    timedOut: () => timedOut,
    release: () => {
      clearTimeout(timer);
      request.signal?.removeEventListener("abort", onAbort);
    },
  };
}

async function handleChat(request: Request): Promise<Response> {
  const parsed = await readQuestion(request);
  if ("error" in parsed) return json({ error: parsed.error }, parsed.status);

  const t0 = Date.now();
  const model = getModel();

  if (isDemoMode()) {
    return json({ answer: demoAnswer(parsed.question), mode: "demo", model, elapsed: secondsSince(t0) });
  }

  const abort = createAbort(request);
  try {
    const resp = await callUpstream({ question: parsed.question, stream: false, signal: abort.signal });
    if (!resp.ok) return json({ error: await upstreamFailure(resp), mode: "live" }, 502);

    const data = (await resp.json()) as { choices?: { message?: { content?: string } }[] };
    const answer = data?.choices?.[0]?.message?.content ?? "";
    return json({ answer, mode: "live", model, elapsed: secondsSince(t0) });
  } catch (err) {
    console.error(`invoke failed: ${errorName(err)}`);
    const message = abort.timedOut() ? "请求通义千问超时，请稍后重试。" : "无法连接通义千问服务，请稍后重试。";
    return json({ error: message, mode: "live" }, 502);
  } finally {
    abort.release();
  }
}

async function handleChatStream(request: Request): Promise<Response> {
  const parsed = await readQuestion(request);
  if ("error" in parsed) return json({ error: parsed.error }, parsed.status);

  const question = parsed.question;
  const model = getModel();
  const demo = isDemoMode();
  const t0 = Date.now();
  const abort = createAbort(request);

  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      let open = true;
      const send = (event: string, data: unknown) => {
        if (!open) return;
        try {
          controller.enqueue(sse(event, data));
        } catch {
          open = false;
        }
      };
      const finish = () => {
        if (!open) return;
        open = false;
        try {
          controller.close();
        } catch {
          // 流已被取消。
        }
        abort.release();
      };

      send("meta", { mode: demo ? "demo" : "live", model });
      try {
        if (demo) {
          for (const chunk of demoChunks(question)) {
            if (abort.signal.aborted) break;
            send("token", { text: chunk });
            await sleep(DEMO_STREAM_DELAY_MS);
          }
          if (!abort.signal.aborted) send("done", { elapsed: secondsSince(t0) });
          finish();
          return;
        }

        const resp = await callUpstream({ question, stream: true, signal: abort.signal });
        if (!resp.ok || !resp.body) {
          send("error", { message: resp.ok ? "通义千问没有返回内容，请稍后重试。" : await upstreamFailure(resp) });
          finish();
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let newline = buffer.indexOf("\n");
          while (newline >= 0) {
            const line = buffer.slice(0, newline).trim();
            buffer = buffer.slice(newline + 1);
            newline = buffer.indexOf("\n");
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (!payload || payload === "[DONE]") continue;
            try {
              const chunk = JSON.parse(payload) as { choices?: { delta?: { content?: string } }[] };
              const text = chunk?.choices?.[0]?.delta?.content;
              if (text) send("token", { text });
            } catch {
              // 忽略无法解析的片段。
            }
          }
        }

        send("done", { elapsed: secondsSince(t0) });
        finish();
      } catch (err) {
        if (abort.signal.aborted) {
          if (abort.timedOut()) send("error", { message: "请求通义千问超时，请稍后重试。" });
          finish();
          return;
        }
        console.error(`stream failed: ${errorName(err)}`);
        send("error", { message: "无法连接通义千问服务，请稍后重试。" });
        finish();
      }
    },
    cancel() {
      abort.release();
    },
  });

  return new Response(body, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      "X-Accel-Buffering": "no",
    },
  });
}

function methodNotAllowed(allow: string): Response {
  return new Response(JSON.stringify({ error: "不支持的请求方法。" }), {
    status: 405,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      Allow: allow,
      "Cache-Control": "no-store",
    },
  });
}

export async function handleRequest(request: Request): Promise<Response> {
  const pathname = new URL(request.url).pathname;
  const route =
    pathname.replace(/^\/(?:functions\/v1\/)?app(?:-d[0-9a-f]{32})?(?=\/|$)/, "") || "/";

  if (route === "/api/status") {
    if (request.method !== "GET") return methodNotAllowed("GET");
    const demo = isDemoMode();
    return json({
      mode: demo ? "demo" : "live",
      configured: !demo,
      model: getModel(),
      engine: "dashscope compatible-mode · qwen",
    });
  }

  if (route === "/api/chat" || route === "/api/chat/stream") {
    if (request.method !== "POST") return methodNotAllowed("POST");
    if (isRateLimited(request)) {
      return json({ error: "请求太频繁了，请稍等几秒再试。" }, 429);
    }
    return route === "/api/chat" ? handleChat(request) : handleChatStream(request);
  }

  return json({ error: "接口不存在。" }, 404);
}

// ---------------------------------------------------------------------------
// 演示模式（站点未配置 DASHSCOPE_API_KEY 时使用）
// ---------------------------------------------------------------------------

function demoAnswer(question: string): string {
  const q = question.toLowerCase();

  if (question.includes("水果")) {
    return (
      "夏天适合吃的水果有很多，推荐这几样：\n\n" +
      "- **西瓜**：含水量高，清热解暑，是天然的“降温神器”\n" +
      "- **甜瓜**：香甜多汁，生津止渴\n" +
      "- **葡萄**：酸甜可口，快速补充能量\n" +
      "- **桃子**：富含膳食纤维和维生素\n" +
      "- **李子**：开胃消食，生津润喉\n\n" +
      "---\n" +
      "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
    );
  }

  if (q.includes("langchain")) {
    return (
      "LangChain 是一个用于构建大语言模型应用的开源框架，核心能力包括：\n\n" +
      "1. **模型接入**：用统一接口调用通义千问等不同大模型\n" +
      "2. **提示词模板**：把提示词参数化、复用化\n" +
      "3. **链式调用**：把多个组件串成一条工作流\n" +
      "4. **记忆与工具**：让模型记住上下文、调用外部工具\n\n" +
      "本教程同款的接入代码如下：\n\n" +
      "```python\n" +
      "from langchain_community.llms import tongyi\n\n" +
      "key = 'sk-xxxxxxxx'\n" +
      "llm = tongyi.Tongyi(api_key=key)\n\n" +
      "info = llm.invoke(\"夏天适合吃什么水果?\")\n" +
      "print(info)\n" +
      "```\n\n" +
      "---\n" +
      "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
    );
  }

  if (question.includes("诗")) {
    return (
      "《夏日湖上》\n\n" +
      "湖光潋滟接晴空，\n" +
      "十里荷香送晚风。\n" +
      "蝉噪绿荫人欲醉，\n" +
      "一篙撑入画图中。\n\n" +
      "---\n" +
      "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
    );
  }

  if (question.includes("介绍") && (question.includes("你") || question.includes("自己"))) {
    return (
      "你好，我是通义千问（Qwen），由阿里云开发的大语言模型。\n\n" +
      "在这个应用里，我通过 LangChain 的 `tongyi.Tongyi` 接入：\n\n" +
      "- 支持 **invoke** 一次性问答\n" +
      "- 支持 **stream** 流式输出\n\n" +
      "---\n" +
      "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
    );
  }

  return (
    `这是一条演示模式的示例回答，你问的是：「${question}」\n\n` +
    "当前站点没有检测到 `DASHSCOPE_API_KEY`，所以还没有连接真实的通义千问。\n\n" +
    "1. 在本地运行时，复制 `.env.example` 为 `.env`\n" +
    "2. 填入在阿里云百炼控制台申请的 API-KEY\n" +
    "3. 重启应用即可切换为真实模型\n\n" +
    "---\n" +
    "*演示模式：以上为内置示例回答。配置 DASHSCOPE_API_KEY 后，将由通义千问实时生成。*"
  );
}

function* demoChunks(question: string): Generator<string> {
  const answer = demoAnswer(question);
  const step = 3;
  for (let i = 0; i < answer.length; i += step) {
    yield answer.slice(i, i + step);
  }
}
