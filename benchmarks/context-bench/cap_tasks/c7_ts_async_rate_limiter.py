"""C7-ts-async-rate-limiter: Sliding-window rate limiter & circuit breaker bug hunt (Node native TS)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Async rate limiter & circuit breaker bug hunt (TypeScript, hidden grading)",
    "writable": True,
    "min_max_steps": 40,
    "prompt": (
        "This TypeScript package (`ratelimit_kit`, run via `node --test`) provides a per-tenant "
        "sliding-window rate limiter, an async circuit breaker, and a guarded gateway client using a "
        "deterministic `Clock`. Several subtle concurrency and boundary bugs exist across the codebase. "
        "Diagnose and fix all four invariants cleanly:\n"
        "1. **Exact sliding-window accounting (`src/window.ts`)**: `SlidingWindowLimiter` enforces "
        "`maxRequests` within a rolling `windowMs` per `tenantId`. Requests at timestamp `t` expire "
        "all entries with `entryTs <= t - windowMs`. Rejected requests MUST NOT consume quota or push "
        "timestamps into the window! `check(tenantId, cost?)` returns `{ allowed, remaining, retryAfterMs }` "
        "where `retryAfterMs` is `0` when allowed, or the exact milliseconds until enough oldest entries "
        "expire to admit `cost` (with `cost` defaulting to `1`; if `cost > maxRequests`, return "
        "`{ allowed: false, remaining, retryAfterMs }` without throwing).\n"
        "2. **Circuit breaker state machine & half-open single-probe race (`src/breaker.ts`)**: "
        "States are `\"closed\" | \"open\" | \"half-open\"`. After `failureThreshold` consecutive failures "
        "in `closed`, transition to `open` for `cooldownMs` (fast-failing calls with `CircuitOpenError` "
        "without invoking `fn`). Once `clock.now() >= openedAt + cooldownMs`, transition to `half-open` "
        "and allow **at most ONE in-flight probe** concurrently (`halfOpenInFlight` guard): concurrent "
        "callers arriving while a probe is in-flight must immediately reject with `CircuitOpenError`! "
        "A successful probe resets failures and transitions to `closed`; a failed probe immediately "
        "re-opens the circuit for a fresh `cooldownMs` from `clock.now()`.\n"
        "3. **Per-tenant isolation & gateway composition (`src/gateway.ts`)**: `TenantGateway.execute(tenantId, fn)` "
        "checks the tenant's rate limit FIRST (returning/throwing `RateLimitError(retryAfterMs)` without "
        "tripping the circuit breaker!), then runs `fn` through that tenant's isolated `CircuitBreaker` "
        "(a failing tenant must NOT open another tenant's circuit!).\n"
        "4. **Metrics accuracy (`src/metrics.ts` + `src/gateway.ts`)**: Track `allowed`, `rateLimited`, "
        "`circuitRejected`, `succeeded`, and `failed` counts per tenant cleanly without double-counting.\n\n"
        "Ensure `node --test` passes and summarize your fixes."
    ),
}

FILES: dict[str, str] = {
    "package.json": '{\n  "name": "ratelimit_kit",\n  "version": "0.1.0",\n  "type": "module",\n  "scripts": {\n    "test": "node --test"\n  }\n}\n',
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
    "src/clock.ts": """export interface Clock {
  now(): number;
}

export class FakeClock implements Clock {
  private currentMs: number;

  constructor(startMs = 1_000_000) {
    this.currentMs = startMs;
  }

  now(): number {
    return this.currentMs;
  }

  advance(deltaMs: number): void {
    if (deltaMs < 0) throw new Error("deltaMs must be >= 0");
    this.currentMs += deltaMs;
  }
}
""",
    "src/errors.ts": """export class RateLimitError extends Error {
  readonly tenantId: string;
  readonly retryAfterMs: number;

  constructor(tenantId: string, retryAfterMs: number) {
    super(`rate limit exceeded for ${tenantId}; retry after ${retryAfterMs}ms`);
    this.name = "RateLimitError";
    this.tenantId = tenantId;
    this.retryAfterMs = retryAfterMs;
  }
}

export class CircuitOpenError extends Error {
  readonly tenantId: string;

  constructor(tenantId: string, detail = "circuit open") {
    super(`${detail} for ${tenantId}`);
    this.name = "CircuitOpenError";
    this.tenantId = tenantId;
  }
}
""",
    "src/window.ts": """import type { Clock } from "./clock.ts";

export interface LimitDecision {
  allowed: boolean;
  remaining: number;
  retryAfterMs: number;
}

export interface WindowConfig {
  maxRequests: number;
  windowMs: number;
}

export class SlidingWindowLimiter {
  private readonly clock: Clock;
  private readonly config: WindowConfig;
  private readonly hits = new Map<string, number[]>();

  constructor(clock: Clock, config: WindowConfig) {
    this.clock = clock;
    this.config = config;
  }

  check(tenantId: string, cost = 1): LimitDecision {
    const now = this.clock.now();
    const list = this.hits.get(tenantId) ?? [];
    // BUG 1: strict `<` instead of `<=` keeps exact-boundary expired entries; also doesn't prune!
    const active = list.filter((ts) => ts > now - this.config.windowMs - 1);
    // BUG 2: pushes timestamps BEFORE checking quota, polluting window on rejected calls!
    for (let i = 0; i < cost; i++) {
      active.push(now);
    }
    this.hits.set(tenantId, active);

    if (active.length > this.config.maxRequests) {
      return {
        allowed: false,
        remaining: 0,
        retryAfterMs: this.config.windowMs, // BUG 3: ignores oldest timestamp expiration!
      };
    }
    return {
      allowed: true,
      remaining: this.config.maxRequests - active.length,
      retryAfterMs: 0,
    };
  }
}
""",
    "src/breaker.ts": """import type { Clock } from "./clock.ts";
import { CircuitOpenError } from "./errors.ts";

export type BreakerState = "closed" | "open" | "half-open";

export interface BreakerConfig {
  failureThreshold: number;
  cooldownMs: number;
}

export class CircuitBreaker {
  private readonly tenantId: string;
  private readonly clock: Clock;
  private readonly config: BreakerConfig;
  private state: BreakerState = "closed";
  private consecutiveFailures = 0;
  private openedAt = 0;

  constructor(tenantId: string, clock: Clock, config: BreakerConfig) {
    this.tenantId = tenantId;
    this.clock = clock;
    this.config = config;
  }

  getState(): BreakerState {
    if (this.state === "open" && this.clock.now() >= this.openedAt + this.config.cooldownMs) {
      return "half-open";
    }
    return this.state;
  }

  async run<T>(fn: () => Promise<T>): Promise<T> {
    const now = this.clock.now();
    if (this.state === "open") {
      if (now < this.openedAt + this.config.cooldownMs) {
        throw new CircuitOpenError(this.tenantId);
      }
      // BUG: transitions to half-open without guarding concurrent probes!
      this.state = "half-open";
    }

    try {
      const value = await fn();
      this.consecutiveFailures = 0;
      this.state = "closed";
      return value;
    } catch (err) {
      this.consecutiveFailures += 1;
      // BUG: in half-open, fails to immediately re-open if failureThreshold > 1!
      if (this.consecutiveFailures >= this.config.failureThreshold) {
        this.state = "open";
        this.openedAt = this.clock.now();
      }
      throw err;
    }
  }
}
""",
    "src/metrics.ts": """export interface TenantMetrics {
  allowed: number;
  rateLimited: number;
  circuitRejected: number;
  succeeded: number;
  failed: number;
}

export class MetricsRegistry {
  private readonly byTenant = new Map<string, TenantMetrics>();

  get(tenantId: string): TenantMetrics {
    let m = this.byTenant.get(tenantId);
    if (!m) {
      m = { allowed: 0, rateLimited: 0, circuitRejected: 0, succeeded: 0, failed: 0 };
      this.byTenant.set(tenantId, m);
    }
    return m;
  }

  snapshot(tenantId: string): TenantMetrics {
    return { ...this.get(tenantId) };
  }
}
""",
    "src/gateway.ts": """import { CircuitBreaker, type BreakerConfig, type BreakerState } from "./breaker.ts";
import type { Clock } from "./clock.ts";
import { CircuitOpenError, RateLimitError } from "./errors.ts";
import { MetricsRegistry, type TenantMetrics } from "./metrics.ts";
import { SlidingWindowLimiter, type WindowConfig } from "./window.ts";

export interface GatewayConfig {
  window: WindowConfig;
  breaker: BreakerConfig;
}

export class TenantGateway {
  private readonly limiter: SlidingWindowLimiter;
  // BUG: single shared circuit breaker across ALL tenants!
  private readonly sharedBreaker: CircuitBreaker;
  private readonly metrics = new MetricsRegistry();

  constructor(clock: Clock, config: GatewayConfig) {
    this.limiter = new SlidingWindowLimiter(clock, config.window);
    this.sharedBreaker = new CircuitBreaker("global", clock, config.breaker);
  }

  breakerState(_tenantId: string): BreakerState {
    return this.sharedBreaker.getState();
  }

  metricsFor(tenantId: string): TenantMetrics {
    return this.metrics.snapshot(tenantId);
  }

  async execute<T>(tenantId: string, fn: () => Promise<T>, cost = 1): Promise<T> {
    const decision = this.limiter.check(tenantId, cost);
    const m = this.metrics.get(tenantId);
    if (!decision.allowed) {
      m.rateLimited += 1;
      throw new RateLimitError(tenantId, decision.retryAfterMs);
    }
    m.allowed += 1;
    try {
      const result = await this.sharedBreaker.run(fn);
      m.succeeded += 1;
      return result;
    } catch (err) {
      if (err instanceof CircuitOpenError) {
        m.circuitRejected += 1;
      } else {
        m.failed += 1;
      }
      throw err;
    }
  }
}
""",
    "src/index.ts": """export { CircuitBreaker } from "./breaker.ts";
export type { BreakerConfig, BreakerState } from "./breaker.ts";
export { FakeClock } from "./clock.ts";
export type { Clock } from "./clock.ts";
export { CircuitOpenError, RateLimitError } from "./errors.ts";
export { TenantGateway } from "./gateway.ts";
export type { GatewayConfig } from "./gateway.ts";
export { MetricsRegistry } from "./metrics.ts";
export type { TenantMetrics } from "./metrics.ts";
export { SlidingWindowLimiter } from "./window.ts";
export type { LimitDecision, WindowConfig } from "./window.ts";
""",
    "test/smoke.test.ts": """import assert from "node:assert/strict";
import test from "node:test";
import { FakeClock, TenantGateway } from "../src/index.ts";

test("smoke: basic gateway request succeeds", async () => {
  const clock = new FakeClock(10_000);
  const gw = new TenantGateway(clock, {
    window: { maxRequests: 3, windowMs: 1_000 },
    breaker: { failureThreshold: 2, cooldownMs: 500 },
  });
  const res = await gw.execute("acme", async () => "ok");
  assert.equal(res, "ok");
  assert.equal(gw.metricsFor("acme").succeeded, 1);
});
""",
}

HIDDEN_GRADING_TEST = """import assert from "node:assert/strict";
import test from "node:test";
import {
  CircuitBreaker,
  CircuitOpenError,
  FakeClock,
  RateLimitError,
  SlidingWindowLimiter,
  TenantGateway,
} from "../src/index.ts";

test("hidden 1: rejected requests do not consume quota and retryAfterMs is exact", () => {
  const clock = new FakeClock(1_000);
  const lim = new SlidingWindowLimiter(clock, { maxRequests: 3, windowMs: 1_000 });

  assert.deepEqual(lim.check("t1"), { allowed: true, remaining: 2, retryAfterMs: 0 });
  clock.advance(200); // 1200
  assert.deepEqual(lim.check("t1"), { allowed: true, remaining: 1, retryAfterMs: 0 });
  clock.advance(200); // 1400
  assert.deepEqual(lim.check("t1"), { allowed: true, remaining: 0, retryAfterMs: 0 });

  // Rejected calls at 1500 & 1600 must NOT consume quota; oldest entry at 1000 expires at 2000.
  clock.advance(100); // 1500
  const r1 = lim.check("t1");
  assert.equal(r1.allowed, false);
  assert.equal(r1.remaining, 0);
  assert.equal(r1.retryAfterMs, 500);

  clock.advance(100); // 1600
  const r2 = lim.check("t1");
  assert.equal(r2.allowed, false);
  assert.equal(r2.retryAfterMs, 400);

  // At exact boundary t=2000 (1000 <= 2000 - 1000), first entry expires -> allowed immediately!
  clock.advance(400); // 2000
  const ok = lim.check("t1");
  assert.equal(ok.allowed, true);
  assert.equal(ok.remaining, 0);
  assert.equal(ok.retryAfterMs, 0);
});

test("hidden 2: multi-cost checks compute exact retryAfterMs and reject cost > maxRequests", () => {
  const clock = new FakeClock(5_000);
  const lim = new SlidingWindowLimiter(clock, { maxRequests: 4, windowMs: 1_000 });

  assert.equal(lim.check("t1", 5).allowed, false);
  assert.equal(lim.check("t1", 2).allowed, true); // two entries at 5000
  clock.advance(300); // 5300
  assert.equal(lim.check("t1", 1).allowed, true); // one entry at 5300 (total 3/4)

  // Requesting cost=3 needs 2 slots freed (3+3-4 = 2 oldest entries, both at 5000 -> expire at 6000).
  clock.advance(100); // 5400
  const rej = lim.check("t1", 3);
  assert.equal(rej.allowed, false);
  assert.equal(rej.retryAfterMs, 600);

  clock.advance(600); // 6000: both 5000 entries expire, only 5300 remains -> cost=3 fits!
  const ok = lim.check("t1", 3);
  assert.equal(ok.allowed, true);
  assert.equal(ok.remaining, 0);
});

test("hidden 3: half-open circuit breaker enforces strict single-probe concurrency and immediate re-open on failure", async () => {
  const clock = new FakeClock(10_000);
  const cb = new CircuitBreaker("t1", clock, { failureThreshold: 3, cooldownMs: 1_000 });

  for (let i = 0; i < 3; i++) {
    await assert.rejects(() => cb.run(async () => { throw new Error("boom"); }), /boom/);
  }
  assert.equal(cb.getState(), "open");

  // Advance past cooldown -> half-open!
  clock.advance(1_000);
  assert.equal(cb.getState(), "half-open");

  let releaseProbe!: () => void;
  const probeGate = new Promise<void>((resolve) => {
    releaseProbe = resolve;
  });
  let fnInvocations = 0;

  const probePromise = cb.run(async () => {
    fnInvocations += 1;
    await probeGate;
    throw new Error("probe-failed");
  });

  // Concurrent second caller MUST immediately reject with CircuitOpenError without invoking fn!
  await assert.rejects(
    () => cb.run(async () => {
      fnInvocations += 1;
      return "should-not-run";
    }),
    CircuitOpenError
  );
  assert.equal(fnInvocations, 1, "concurrent half-open caller must not invoke fn");

  // Probe fails at t=11200 -> circuit MUST immediately re-open with fresh cooldown from 11200!
  clock.advance(200);
  releaseProbe();
  await assert.rejects(() => probePromise, /probe-failed/);
  assert.equal(cb.getState(), "open");

  clock.advance(999); // 12199 < 12200 -> still open
  assert.equal(cb.getState(), "open");
  clock.advance(1); // 12200 -> half-open again
  assert.equal(cb.getState(), "half-open");

  const recovered = await cb.run(async () => "healthy");
  assert.equal(recovered, "healthy");
  assert.equal(cb.getState(), "closed");
});

test("hidden 4: per-tenant breaker isolation and rate limits never trip circuit breaker", async () => {
  const clock = new FakeClock(20_000);
  const gw = new TenantGateway(clock, {
    window: { maxRequests: 2, windowMs: 1_000 },
    breaker: { failureThreshold: 2, cooldownMs: 5_000 },
  });

  // Tenant A hits rate limit repeatedly -> its circuit MUST stay closed.
  await gw.execute("A", async () => "ok1");
  await gw.execute("A", async () => "ok2");
  for (let i = 0; i < 4; i++) {
    await assert.rejects(() => gw.execute("A", async () => "no"), RateLimitError);
  }
  assert.equal(gw.breakerState("A"), "closed");

  // Tenant B fails twice -> B's circuit opens, A's remains closed and serves after window expires.
  await assert.rejects(() => gw.execute("B", async () => { throw new Error("b1"); }), /b1/);
  await assert.rejects(() => gw.execute("B", async () => { throw new Error("b2"); }), /b2/);
  assert.equal(gw.breakerState("B"), "open");
  assert.equal(gw.breakerState("A"), "closed");

  clock.advance(1_000);
  assert.equal(await gw.execute("A", async () => "a-still-works"), "a-still-works");
  await assert.rejects(() => gw.execute("B", async () => "b-blocked"), CircuitOpenError);
});

test("hidden 5: per-tenant metrics remain exact across allowed, rate-limited, circuit-rejected, and failed calls", async () => {
  const clock = new FakeClock(30_000);
  const gw = new TenantGateway(clock, {
    window: { maxRequests: 5, windowMs: 1_000 },
    breaker: { failureThreshold: 2, cooldownMs: 2_000 },
  });

  await gw.execute("X", async () => 1);
  await assert.rejects(() => gw.execute("X", async () => { throw new Error("f1"); }));
  await assert.rejects(() => gw.execute("X", async () => { throw new Error("f2"); }));
  await assert.rejects(() => gw.execute("X", async () => 2), CircuitOpenError);
  await assert.rejects(() => gw.execute("X", async () => 3), CircuitOpenError);
  // 6th call within window hits rate limit BEFORE breaker
  await assert.rejects(() => gw.execute("X", async () => 4), RateLimitError);

  assert.deepEqual(gw.metricsFor("X"), {
    allowed: 5,
    rateLimited: 1,
    circuitRejected: 2,
    succeeded: 1,
    failed: 2,
  });
});
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "ratelimit_kit"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    del target_dir
    hidden_path = workspace / "test" / "hidden_grading.test.ts"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["node", "--test", "test/smoke.test.ts", "test/hidden_grading.test.ts"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        return False, "node binary not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "node --test verification timed out"
    out = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        tail = [line for line in out.strip().splitlines() if line.strip()][-8:]
        return False, "hidden/smoke tests failed: " + " | ".join(tail)[:220]
    if "hidden 5:" not in out:
        return False, "hidden_grading.test.ts did not execute all 5 hidden tests"

    tsc_bin = shutil.which("tsc")
    if tsc_bin:
        try:
            tc = subprocess.run(
                [tsc_bin, "--noEmit"],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if tc.returncode != 0:
                tail = (tc.stdout + "\n" + tc.stderr).strip().splitlines()[-5:]
                return False, "tsc --noEmit failed: " + " | ".join(tail)[:220]
        except subprocess.TimeoutExpired:
            return False, "tsc --noEmit timed out"

    return True, "pass (smoke + 5/5 hidden TS rate-limiter/breaker tests)"
