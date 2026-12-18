// ---------- Types ----------
type StreamEvent = { type: string; [key: string]: any };

interface ToolCall {
  id: string;
  name: string;
  input: unknown;
}

interface StreamResult {
  text: string;
  tool_calls: ToolCall[];
  stop_reason: string | null;
  output_tokens: number;
}

// ---------- 1) process_stream ----------
export class StreamError extends Error {
  errorType: string;
  constructor(errorType: string, message: string) {
    super(`Stream error (${errorType}): ${message}`);
    this.name = "StreamError";
    this.errorType = errorType;
  }
}

export function process_stream(events: StreamEvent[]): StreamResult {
  let text = "";
  const tool_calls: ToolCall[] = [];
  let stop_reason: string | null = null;
  let output_tokens = 0;

  
  const toolBlocks = new Map<number, { id: string; name: string; json: string }>();

  for (const ev of events) {
    switch (ev.type) {
      case "ping":
        break; // ignore

      case "message_start":
        output_tokens = ev.message?.usage?.output_tokens ?? 0;
        break;

      case "content_block_start": {
        const block = ev.content_block;
        if (block?.type === "tool_use") {
          toolBlocks.set(ev.index, { id: block.id, name: block.name, json: "" });
        }
        break;
      }

      case "content_block_delta": {
        const delta = ev.delta;
        if (delta?.type === "text_delta") {
          text += delta.text;
        } else if (delta?.type === "input_json_delta") {
          const tb = toolBlocks.get(ev.index);
          if (tb) tb.json += delta.partial_json;
        }
        break;
      }

      case "content_block_stop": {
        const tb = toolBlocks.get(ev.index);
        if (tb) {
          // Empty string means a tool with no arguments
          const input = tb.json.trim() === "" ? {} : JSON.parse(tb.json);
          tool_calls.push({ id: tb.id, name: tb.name, input });
          toolBlocks.delete(ev.index);
        }
        break;
      }

      case "message_delta":
        if (ev.delta?.stop_reason !== undefined) stop_reason = ev.delta.stop_reason;
       
        if (ev.usage?.output_tokens !== undefined) output_tokens = ev.usage.output_tokens;
        break;

      case "message_stop":
        break;

      case "error":
        throw new StreamError(ev.error?.type ?? "unknown_error", ev.error?.message ?? "");

      default:
        break; 
    }
  }

  return { text, tool_calls, stop_reason, output_tokens };
}

// ---------- 2) call_with_retry ----------
export class ApiError extends Error {
  status: number;
  retryAfter?: number; 
  constructor(status: number, message = "", retryAfter?: number) {
    super(message || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

export interface Client {
  create(request: unknown): Promise<unknown>;
}

const RETRYABLE = new Set([429, 500, 529]);


export interface RetryOptions {
  sleep?: (ms: number) => Promise<void>;
  random?: () => number;
  log?: (msg: string) => void;
}

export async function call_with_retry(
  client: Client,
  request: unknown,
  max_retries = 3,
  opts: RetryOptions = {}
): Promise<unknown> {
  const sleep = opts.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  const random = opts.random ?? Math.random;
  const log = opts.log ?? (() => {});

  for (let attempt = 0; ; attempt++) {
    try {
      return await client.create(request);
    } catch (err) {
      const status = (err as ApiError)?.status;
      const retryable = typeof status === "number" && RETRYABLE.has(status);
      if (!retryable || attempt >= max_retries) throw err;

      const retryAfter = (err as ApiError).retryAfter;
      const backoff = Math.min(0.5 * 2 ** attempt, 8);
      const jitter = random() * 0.25 * backoff;
      let delaySec = backoff + jitter;
      
      if (typeof retryAfter === "number") delaySec = Math.max(delaySec, retryAfter);

      log(`attempt ${attempt + 1} failed with ${status}; retrying in ${delaySec.toFixed(2)}s`);
      await sleep(delaySec * 1000);
    }
  }
}

// ---------- 3) Tests ----------
function assert(cond: boolean, msg: string) {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

class FakeClient implements Client {
  calls = 0;
  constructor(private script: Array<ApiError | { ok: unknown }>) {}
  async create(_req: unknown) {
    const step = this.script[Math.min(this.calls, this.script.length - 1)];
    this.calls++;
    if (step instanceof ApiError) throw step;
    return step.ok;
  }
}

async function runTests() {
  const sleeps: number[] = [];
  const opts: RetryOptions = {
    sleep: async (ms) => { sleeps.push(ms); },
    random: () => 0.5,
    log: (m) => console.log("   ", m),
  };

  // Test A: 429 twice then success
  console.log("Test A: fails 2x with 429, then succeeds");
  const a = new FakeClient([
    new ApiError(429, "rate limited", 2),
    new ApiError(429, "rate limited"),    
    { ok: { id: "msg_ok" } },
  ]);
  const resA = await call_with_retry(a, { prompt: "hi" }, 3, opts);
  assert(a.calls === 3, `expected 3 calls, got ${a.calls}`);
  assert((resA as any).id === "msg_ok", "expected success result");
  assert(sleeps.length === 2, "expected 2 sleeps");
  assert(sleeps[0] >= 2000, `first wait should honour retry-after (got ${sleeps[0]}ms)`);
  console.log(`  PASS (calls=${a.calls}, waits=${sleeps.map((s) => s + "ms").join(", ")})\n`);

  // Test B: 401 must not retry
  console.log("Test B: 401 must not be retried");
  sleeps.length = 0;
  const b = new FakeClient([new ApiError(401, "invalid x-api-key")]);
  let thrown: unknown = null;
  try {
    await call_with_retry(b, { prompt: "hi" }, 3, opts);
  } catch (e) {
    thrown = e;
  }
  assert(thrown instanceof ApiError && thrown.status === 401, "expected 401 to be re-raised");
  assert(b.calls === 1, `expected 1 call, got ${b.calls}`);
  assert(sleeps.length === 0, "expected no sleeping");
  console.log(`  PASS (calls=${b.calls}, error=${(thrown as ApiError).status}, no sleep)\n`);

  // Bonus checks
  console.log("Extra: 529 exhausts retries and re-raises; 413 and 400 not retried");
  sleeps.length = 0;
  const c = new FakeClient([new ApiError(529, "overloaded")]);
  let t2: unknown = null;
  try { await call_with_retry(c, {}, 3, { ...opts, log: () => {} }); } catch (e) { t2 = e; }
  assert(t2 instanceof ApiError && c.calls === 4, `529: expected 4 calls (1 + 3 retries), got ${c.calls}`);
  for (const code of [400, 413]) {
    const d = new FakeClient([new ApiError(code)]);
    try { await call_with_retry(d, {}, 3, opts); } catch {}
    assert(d.calls === 1, `${code} must not retry`);
  }
  console.log("  PASS\n");

  // process_stream error event test
  console.log("Extra: error event raises with the error type");
  let se: unknown = null;
  try {
    process_stream([
      { type: "message_start", message: { usage: { output_tokens: 1 } } },
      { type: "error", error: { type: "overloaded_error", message: "Overloaded" } },
    ]);
  } catch (e) { se = e; }
  assert(se instanceof StreamError && se.errorType === "overloaded_error", "expected StreamError");
  console.log(`  PASS (${(se as Error).message})\n`);
}

// ---------- Your events ----------
const events: StreamEvent[] = [
  { type: "message_start", message: { id: "msg_239", content: [], usage: { input_tokens: 20, output_tokens: 1 } } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Checking order s" } },
  { type: "ping" },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "tatus." } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "toolu_46732", name: "get_order", input: {} } },
  { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"order_id": "A-' } },
  { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '100"}' } },
  { type: "content_block_stop", index: 1 },
  { type: "message_delta", delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 42 } },
  { type: "message_stop" },
];

(async () => {
  console.log("=== process_stream output ===");
  console.log(JSON.stringify(process_stream(events), null, 2));
  console.log("\n=== test output ===");
  await runTests();
  console.log("All tests passed.");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});