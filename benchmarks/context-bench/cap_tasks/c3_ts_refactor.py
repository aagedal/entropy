"""C3-ts-api-refactor: 15-file cascading TypeScript contract refactor (Node 26 native TS)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Cascading 15-file API refactor (TypeScript event pipeline, hidden grading)",
    "writable": True,
    "min_max_steps": 45,
    "prompt": (
        "This TypeScript package (`eventpipe`, run via `node --test`) implements an event pipeline "
        "with middleware, handlers, a registry, and a legacy wire adapter across 15 files. "
        "Perform the following cascading API refactor across the entire package:\n"
        "1. **Evolve `PipelineEvent` (`src/types.ts` + all callers)**:\n"
        "   - Replace top-level `source: string` with `meta: { source: string; attempt: number }`.\n"
        "   - Add required `correlationId: string`.\n"
        "2. **Evolve `HandlerResult` (`src/types.ts` + all middleware/handlers/pipeline)**:\n"
        "   - Replace `{ ok: boolean; output?: unknown; error?: string }` with a strict discriminated union:\n"
        "     - `{ kind: \"ok\"; correlationId: string; output: unknown; tags: string[] }`\n"
        "     - `{ kind: \"halt\"; correlationId: string; reason: string; code: number }`\n"
        "     - `{ kind: \"error\"; correlationId: string; code: string; message: string; retryable: boolean }`\n"
        "3. **Pipeline & middleware semantics (`src/pipeline.ts`, `src/middleware/*`, `src/handlers/*`)**:\n"
        "   - `authMiddleware`: unauthorized events return `{ kind: \"halt\", correlationId: event.correlationId, reason: \"unauthorized\", code: 401 }`.\n"
        "   - `rateLimitMiddleware`: exceeded limits return `{ kind: \"halt\", correlationId: event.correlationId, reason: \"rate_limited\", code: 429 }`.\n"
        "   - `auditMiddleware`: records `{ id, correlationId, source: event.meta.source, attempt: event.meta.attempt, kind: result.kind }` and appends `\"audited\"` to `result.tags` when `result.kind === \"ok\"`.\n"
        "   - `EventPipeline.dispatch(event)`: unknown event type returns `{ kind: \"error\", correlationId: event.correlationId, code: \"UNKNOWN_TYPE\", message: ..., retryable: false }`; any thrown exception from middleware/handler is caught and returned as `{ kind: \"error\", correlationId: event.correlationId, code: \"UNHANDLED\", message: ..., retryable: false }`; a `\"halt\"` result short-circuits immediately without invoking downstream handlers.\n"
        "4. **Backwards-compatible legacy adapter (`src/adapters/legacy.ts`)**:\n"
        "   - `fromLegacyEvent(legacy)` maps `{ id, type, source, payload, correlationId? }` -> new `PipelineEvent` with `correlationId: legacy.correlationId ?? \"legacy-\" + legacy.id` and `meta: { source: legacy.source, attempt: 1 }`.\n"
        "   - `toLegacyResult(result)` maps all three `HandlerResult` variants back to `{ ok: boolean; output?: unknown; error?: string }` (`ok` -> `{ ok: true, output }`; `halt` -> `{ ok: false, error: `${code}:${reason}` }`; `error` -> `{ ok: false, error: `${code}:${message}` }`).\n\n"
        "Update `test/smoke.test.ts` to match the new API, run `node --test` to confirm all tests pass, "
        "and summarize your changes."
    ),
}

FILES: dict[str, str] = {
    "package.json": '{\n  "name": "eventpipe",\n  "version": "0.1.0",\n  "type": "module",\n  "scripts": {\n    "test": "node --test"\n  }\n}\n',
    "tsconfig.json": """{
  "compilerOptions": {
    "target": "ES2023",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "strict": true,
    "noEmit": true,
    "allowImportingTsExtensions": true,
    "erasableSyntaxOnly": true
  },
  "include": ["src/**/*.ts"]
}
""",
    "src/types.ts": """export interface PipelineEvent {
  id: string;
  type: string;
  source: string;
  payload: Record<string, unknown>;
}

export interface HandlerResult {
  ok: boolean;
  output?: unknown;
  error?: string;
}

export interface ExecutionContext {
  allowedSources: Set<string>;
  maxPerSource: number;
  sourceCounts: Map<string, number>;
  auditLog: AuditEntry[];
  metrics: Map<string, number>;
}

export interface AuditEntry {
  id: string;
  source: string;
  ok: boolean;
}

export type EventHandler = (
  event: PipelineEvent,
  ctx: ExecutionContext
) => Promise<HandlerResult> | HandlerResult;

export type NextFn = (event: PipelineEvent) => Promise<HandlerResult>;

export type Middleware = (
  event: PipelineEvent,
  ctx: ExecutionContext,
  next: NextFn
) => Promise<HandlerResult>;
""",
    "src/errors.ts": """export class PipelineError extends Error {
  code: string;
  retryable: boolean;

  constructor(code: string, message: string, retryable = false) {
    super(message);
    this.name = "PipelineError";
    this.code = code;
    this.retryable = retryable;
  }
}

export function formatUnknownError(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}
""",
    "src/context.ts": """import type { ExecutionContext } from "./types.ts";

export function createContext(
  allowedSources: string[] = ["web", "cli", "worker"],
  maxPerSource = 100
): ExecutionContext {
  return {
    allowedSources: new Set(allowedSources),
    maxPerSource,
    sourceCounts: new Map(),
    auditLog: [],
    metrics: new Map(),
  };
}
""",
    "src/registry.ts": """import type { EventHandler } from "./types.ts";

export class HandlerRegistry {
  handlers: Map<string, EventHandler>;

  constructor() {
    this.handlers = new Map();
  }

  register(eventType: string, handler: EventHandler): void {
    this.handlers.set(eventType, handler);
  }

  get(eventType: string): EventHandler | undefined {
    return this.handlers.get(eventType);
  }

  has(eventType: string): boolean {
    return this.handlers.has(eventType);
  }

  types(): string[] {
    return Array.from(this.handlers.keys()).sort();
  }
}
""",
    "src/middleware/auth.ts": """import type { Middleware } from "../types.ts";

export const authMiddleware: Middleware = async (event, ctx, next) => {
  if (!ctx.allowedSources.has(event.source)) {
    return { ok: false, error: "unauthorized" };
  }
  return next(event);
};
""",
    "src/middleware/rateLimit.ts": """import type { Middleware } from "../types.ts";

export const rateLimitMiddleware: Middleware = async (event, ctx, next) => {
  const current = ctx.sourceCounts.get(event.source) ?? 0;
  if (current >= ctx.maxPerSource) {
    return { ok: false, error: "rate_limited" };
  }
  ctx.sourceCounts.set(event.source, current + 1);
  return next(event);
};
""",
    "src/middleware/audit.ts": """import type { Middleware } from "../types.ts";

export const auditMiddleware: Middleware = async (event, ctx, next) => {
  const result = await next(event);
  ctx.auditLog.push({
    id: event.id,
    source: event.source,
    ok: result.ok,
  });
  return result;
};
""",
    "src/handlers/ingest.ts": """import type { EventHandler } from "../types.ts";

export const ingestHandler: EventHandler = (event) => {
  const records = Array.isArray(event.payload.records) ? event.payload.records : [];
  if (records.length === 0) {
    return { ok: false, error: "EMPTY_BATCH:no records" };
  }
  return {
    ok: true,
    output: {
      ingested: records.length,
      source: event.source,
    },
  };
};
""",
    "src/handlers/transform.ts": """import type { EventHandler } from "../types.ts";

export const transformHandler: EventHandler = (event) => {
  const raw = typeof event.payload.text === "string" ? event.payload.text : "";
  if (!raw.trim()) {
    return { ok: false, error: "INVALID_TEXT:text is required" };
  }
  return {
    ok: true,
    output: {
      normalized: raw.trim().toUpperCase(),
      source: event.source,
    },
  };
};
""",
    "src/handlers/dispatch.ts": """import type { EventHandler } from "../types.ts";

export const dispatchHandler: EventHandler = (event) => {
  const target = typeof event.payload.target === "string" ? event.payload.target : "";
  if (!target) {
    return { ok: false, error: "MISSING_TARGET:target is required" };
  }
  return {
    ok: true,
    output: {
      dispatchedTo: target,
      eventId: event.id,
      source: event.source,
    },
  };
};
""",
    "src/handlers/metrics.ts": """import type { EventHandler } from "../types.ts";

export const metricsHandler: EventHandler = (event, ctx) => {
  const key = typeof event.payload.metric === "string" ? event.payload.metric : "default";
  const inc = typeof event.payload.delta === "number" ? event.payload.delta : 1;
  const nextVal = (ctx.metrics.get(key) ?? 0) + inc;
  ctx.metrics.set(key, nextVal);
  return {
    ok: true,
    output: { metric: key, value: nextVal, source: event.source },
  };
};
""",
    "src/adapters/legacy.ts": """import type { HandlerResult, PipelineEvent } from "../types.ts";

export interface LegacyEvent {
  id: string;
  type: string;
  source: string;
  payload: Record<string, unknown>;
  correlationId?: string;
}

export interface LegacyResult {
  ok: boolean;
  output?: unknown;
  error?: string;
}

export function fromLegacyEvent(legacy: LegacyEvent): PipelineEvent {
  return {
    id: legacy.id,
    type: legacy.type,
    source: legacy.source,
    payload: legacy.payload,
  };
}

export function toLegacyResult(result: HandlerResult): LegacyResult {
  return {
    ok: result.ok,
    output: result.output,
    error: result.error,
  };
}
""",
    "src/pipeline.ts": """import { HandlerRegistry } from "./registry.ts";
import type { ExecutionContext, HandlerResult, Middleware, PipelineEvent } from "./types.ts";

export class EventPipeline {
  registry: HandlerRegistry;
  middlewares: Middleware[];
  ctx: ExecutionContext;

  constructor(registry: HandlerRegistry, ctx: ExecutionContext, middlewares: Middleware[] = []) {
    this.registry = registry;
    this.ctx = ctx;
    this.middlewares = middlewares;
  }

  async dispatch(event: PipelineEvent): Promise<HandlerResult> {
    const handler = this.registry.get(event.type);
    const executeHandler = async (ev: PipelineEvent): Promise<HandlerResult> => {
      if (!handler) {
        return { ok: false, error: `unknown event type: ${ev.type}` };
      }
      return handler(ev, this.ctx);
    };

    let idx = 0;
    const run = async (ev: PipelineEvent): Promise<HandlerResult> => {
      if (idx < this.middlewares.length) {
        const mw = this.middlewares[idx++];
        return mw(ev, this.ctx, run);
      }
      return executeHandler(ev);
    };
    return run(event);
  }
}
""",
    "src/index.ts": """export * from "./types.ts";
export * from "./errors.ts";
export * from "./context.ts";
export * from "./registry.ts";
export * from "./pipeline.ts";
export * from "./middleware/auth.ts";
export * from "./middleware/rateLimit.ts";
export * from "./middleware/audit.ts";
export * from "./handlers/ingest.ts";
export * from "./handlers/transform.ts";
export * from "./handlers/dispatch.ts";
export * from "./handlers/metrics.ts";
export * from "./adapters/legacy.ts";
""",
    "test/smoke.test.ts": """import assert from "node:assert/strict";
import test from "node:test";
import {
  EventPipeline,
  HandlerRegistry,
  auditMiddleware,
  authMiddleware,
  createContext,
  dispatchHandler,
  ingestHandler,
  metricsHandler,
  rateLimitMiddleware,
  transformHandler,
} from "../src/index.ts";

test("smoke pipeline dispatches built-in handlers", async () => {
  const reg = new HandlerRegistry();
  reg.register("ingest", ingestHandler);
  reg.register("transform", transformHandler);
  reg.register("dispatch", dispatchHandler);
  reg.register("metrics", metricsHandler);

  const ctx = createContext(["web"], 10);
  const pipe = new EventPipeline(reg, ctx, [auditMiddleware, authMiddleware, rateLimitMiddleware]);
  const res = await pipe.dispatch({
    id: "e1",
    type: "transform",
    source: "web",
    payload: { text: "hello" },
  });
  assert.equal(res.ok, true);
  assert.deepEqual((res.output as { normalized: string }).normalized, "HELLO");
});
""",
}

HIDDEN_GRADING_TEST = """import assert from "node:assert/strict";
import test from "node:test";
import {
  EventPipeline,
  HandlerRegistry,
  auditMiddleware,
  authMiddleware,
  createContext,
  dispatchHandler,
  fromLegacyEvent,
  ingestHandler,
  metricsHandler,
  rateLimitMiddleware,
  toLegacyResult,
  transformHandler,
} from "../src/index.ts";

function buildStandardPipeline(maxPerSource = 5) {
  const reg = new HandlerRegistry();
  reg.register("ingest", ingestHandler);
  reg.register("transform", transformHandler);
  reg.register("dispatch", dispatchHandler);
  reg.register("metrics", metricsHandler);
  const ctx = createContext(["web", "cli"], maxPerSource);
  const pipe = new EventPipeline(reg, ctx, [auditMiddleware, authMiddleware, rateLimitMiddleware]);
  return { reg, ctx, pipe };
}

test("hidden 1: ok results propagate correlationId, tags, and audit metadata", async () => {
  const { ctx, pipe } = buildStandardPipeline();
  const res = await pipe.dispatch({
    id: "ev-1",
    type: "ingest",
    correlationId: "corr-101",
    meta: { source: "web", attempt: 2 },
    payload: { records: [1, 2, 3] },
  });
  assert.equal(res.kind, "ok");
  assert.equal(res.correlationId, "corr-101");
  assert.ok(Array.isArray(res.tags) && res.tags.includes("audited"), `expected audited tag, got ${JSON.stringify(res)}`);
  assert.equal(ctx.auditLog.length, 1);
  assert.equal(ctx.auditLog[0].correlationId, "corr-101");
  assert.equal(ctx.auditLog[0].source, "web");
  assert.equal(ctx.auditLog[0].attempt, 2);
  assert.equal(ctx.auditLog[0].kind, "ok");
});

test("hidden 2: auth and rateLimit return halt union variants and short-circuit handlers", async () => {
  let handlerCalled = false;
  const { reg, ctx, pipe } = buildStandardPipeline(1);
  reg.register("probe", (ev) => {
    handlerCalled = true;
    return { kind: "ok", correlationId: ev.correlationId, output: "ran", tags: [] };
  });

  // Unauthorized -> halt 401 without calling handler.
  const unauth = await pipe.dispatch({
    id: "ev-2",
    type: "probe",
    correlationId: "corr-unauth",
    meta: { source: "evil", attempt: 1 },
    payload: {},
  });
  assert.equal(unauth.kind, "halt");
  assert.equal(unauth.code, 401);
  assert.equal(unauth.reason, "unauthorized");
  assert.equal(unauth.correlationId, "corr-unauth");
  assert.equal(handlerCalled, false, "unauthorized halt must short-circuit handler");

  // First authorized call passes; second hits rateLimit 429 halt without calling handler.
  const ok1 = await pipe.dispatch({
    id: "ev-3",
    type: "probe",
    correlationId: "corr-ok",
    meta: { source: "cli", attempt: 1 },
    payload: {},
  });
  assert.equal(ok1.kind, "ok");
  assert.equal(handlerCalled, true);

  handlerCalled = false;
  const rl = await pipe.dispatch({
    id: "ev-4",
    type: "probe",
    correlationId: "corr-rl",
    meta: { source: "cli", attempt: 1 },
    payload: {},
  });
  assert.equal(rl.kind, "halt");
  assert.equal(rl.code, 429);
  assert.equal(rl.reason, "rate_limited");
  assert.equal(rl.correlationId, "corr-rl");
  assert.equal(handlerCalled, false, "rateLimit halt must short-circuit handler");
  assert.equal(ctx.auditLog[ctx.auditLog.length - 1].kind, "halt");
});

test("hidden 3: unknown event types and thrown exceptions produce structured error union", async () => {
  const { reg, pipe } = buildStandardPipeline();
  reg.register("explode", () => {
    throw new Error("kaboom");
  });

  const unk = await pipe.dispatch({
    id: "ev-5",
    type: "does_not_exist",
    correlationId: "corr-unk",
    meta: { source: "web", attempt: 1 },
    payload: {},
  });
  assert.equal(unk.kind, "error");
  assert.equal(unk.code, "UNKNOWN_TYPE");
  assert.equal(unk.retryable, false);
  assert.equal(unk.correlationId, "corr-unk");

  const boom = await pipe.dispatch({
    id: "ev-6",
    type: "explode",
    correlationId: "corr-boom",
    meta: { source: "web", attempt: 3 },
    payload: {},
  });
  assert.equal(boom.kind, "error");
  assert.equal(boom.code, "UNHANDLED");
  assert.equal(boom.retryable, false);
  assert.equal(boom.correlationId, "corr-boom");
  assert.ok(boom.message.includes("kaboom"));
});

test("hidden 4: all 4 built-in handlers return valid discriminated union results", async () => {
  const { pipe } = buildStandardPipeline(20);
  const t = await pipe.dispatch({
    id: "ev-t",
    type: "transform",
    correlationId: "c-t",
    meta: { source: "web", attempt: 1 },
    payload: { text: "  rust  " },
  });
  assert.equal(t.kind, "ok");
  assert.equal((t.output as { normalized: string }).normalized, "RUST");

  const d = await pipe.dispatch({
    id: "ev-d",
    type: "dispatch",
    correlationId: "c-d",
    meta: { source: "cli", attempt: 1 },
    payload: { target: "queue-a" },
  });
  assert.equal(d.kind, "ok");
  assert.equal((d.output as { dispatchedTo: string }).dispatchedTo, "queue-a");

  const m = await pipe.dispatch({
    id: "ev-m",
    type: "metrics",
    correlationId: "c-m",
    meta: { source: "web", attempt: 1 },
    payload: { metric: "hits", delta: 5 },
  });
  assert.equal(m.kind, "ok");
  assert.equal((m.output as { value: number }).value, 5);

  const badIngest = await pipe.dispatch({
    id: "ev-bad",
    type: "ingest",
    correlationId: "c-bad",
    meta: { source: "web", attempt: 1 },
    payload: { records: [] },
  });
  assert.equal(badIngest.kind, "error");
  assert.equal(badIngest.correlationId, "c-bad");
});

test("hidden 5: legacy adapter round-trips events and all 3 result union variants", async () => {
  const ev1 = fromLegacyEvent({
    id: "42",
    type: "transform",
    source: "web",
    payload: { text: "ok" },
  });
  assert.equal(ev1.correlationId, "legacy-42");
  assert.deepEqual(ev1.meta, { source: "web", attempt: 1 });

  const ev2 = fromLegacyEvent({
    id: "43",
    type: "transform",
    source: "cli",
    correlationId: "explicit-99",
    payload: { text: "ok" },
  });
  assert.equal(ev2.correlationId, "explicit-99");

  assert.deepEqual(
    toLegacyResult({ kind: "ok", correlationId: "c1", output: { n: 1 }, tags: ["audited"] }),
    { ok: true, output: { n: 1 } }
  );
  assert.deepEqual(
    toLegacyResult({ kind: "halt", correlationId: "c2", reason: "unauthorized", code: 401 }),
    { ok: false, error: "401:unauthorized" }
  );
  assert.deepEqual(
    toLegacyResult({ kind: "error", correlationId: "c3", code: "UNHANDLED", message: "boom", retryable: false }),
    { ok: false, error: "UNHANDLED:boom" }
  );
});
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "eventpipe"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, _target_dir: Path) -> tuple[bool, str]:
    hidden_path = workspace / "test" / "hidden_grading.test.ts"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["node", "--test"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        return False, "node binary not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "node --test verification timed out"
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-10:]
        return False, "node --test failed: " + " | ".join(tail)[:220]
    if "hidden 5:" not in (res.stdout + res.stderr):
        return False, "hidden_grading.test.ts did not run"

    # Optional strict typecheck if `tsc` is installed.
    tsc_bin = shutil.which("tsc")
    if tsc_bin:
        try:
            tc = subprocess.run(
                [tsc_bin, "--noEmit"],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return False, "tsc --noEmit timed out"
        if tc.returncode != 0:
            tail = (tc.stdout + "\n" + tc.stderr).strip().splitlines()[-5:]
            return False, "tsc --noEmit failed: " + " | ".join(tail)[:220]
        return True, "pass (node --test + 5/5 hidden + tsc --noEmit)"

    return True, "pass (node --test + 5/5 hidden grading tests)"
