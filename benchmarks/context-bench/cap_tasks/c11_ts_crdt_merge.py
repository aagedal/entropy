"""C11-ts-crdt-merge: Tight-24k-ctx LWW-Map + vector-clock delta-CRDT engine (Node native TS)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Tight-24k-ctx LWW-Map & vector-clock delta-CRDT engine (TypeScript, hidden grading)",
    "writable": True,
    "context_window_override": 24576,
    "min_max_steps": 45,
    "prompt": (
        "This TypeScript package (`crdt_sync`, run via `node --test`, tested under a tight 24k context window) "
        "implements a replicated Last-Write-Wins (LWW) key-value map with vector clocks, delta-state sync, "
        "and causal tombstone garbage collection across 7 modules. Implement and fix all five invariants cleanly:\n"
        "1. **Hybrid/Logical Timestamp Ordering (`src/clock.ts`)**: `compareStamp(a, b)` orders `{ ts, nodeId }` "
        "by numeric `ts` ascending, breaking ties deterministically by lexicographical `nodeId` (`a.nodeId < b.nodeId ? -1 : 1`). "
        "`VectorClock` tracks `{ [nodeId]: seq }` with `increment(nodeId)`, `merge(other)` (pointwise max), "
        "`dominates(other)`, and `snapshot()`.\n"
        "2. **LWW-Map CRDT semantics (`src/lww_map.ts`)**: `set(key, value)` and `delete(key)` advance this "
        "replica's logical clock (`ts = max(localTs, maxSeenTs) + 1`), increment this replica's entry in the "
        "vector clock, and store an entry `{ key, value, deleted, stamp: { ts, nodeId }, originSeq }` (tombstone "
        "when `deleted: true`). `merge(other)` MUST be **commutative, associative, and idempotent**: for every key, "
        "keep the entry with the higher `compareStamp` (if equal stamp, keep existing; NEVER resurrect a key "
        "whose tombstone has a higher stamp!), and merge vector clocks + update `localTs = max(localTs, maxEntryTs)`.\n"
        "3. **Delta-state synchronization (`src/sync.ts` + `src/lww_map.ts`)**: `diffSince(remoteClock)` returns "
        "a `DeltaPayload` containing ONLY entries whose `originSeq > (remoteClock[entry.stamp.nodeId] ?? 0)` "
        "(plus the sender's current vector clock), and `applyDelta(delta)` merges those entries and vector clock "
        "so partial network sync converges identically to full-state `merge()` while transmitting minimal entries.\n"
        "4. **Causal tombstone GC (`src/gc.ts` + `src/lww_map.ts`)**: `compactTombstones(stableClock)` permanently "
        "removes `deleted: true` entries ONLY when `entry.originSeq <= (stableClock[entry.stamp.nodeId] ?? 0)` "
        "(never drop tombstones that some replica has not yet observed, and never drop live entries!), returning "
        "the count of tombstones removed.\n"
        "5. **JSON Serialization Round-Trip (`src/codec.ts`)**: `serializeReplica(map)` and `deserializeReplica(json, nodeId)` "
        "preserve all live keys, tombstones, stamps, `originSeq`, and vector clock faithfully.\n\n"
        "Ensure `node --test` passes and summarize your implementation."
    ),
}

FILES: dict[str, str] = {
    "package.json": '{\n  "name": "crdt_sync",\n  "version": "0.1.0",\n  "type": "module",\n  "scripts": {\n    "test": "node --test"\n  }\n}\n',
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
    "src/types.ts": """export interface Stamp {
  ts: number;
  nodeId: string;
}

export type ClockMap = Record<string, number>;

export interface MapEntry {
  key: string;
  value: unknown;
  deleted: boolean;
  stamp: Stamp;
  originSeq: number;
}

export interface DeltaPayload {
  entries: MapEntry[];
  clock: ClockMap;
}
""",
    "src/clock.ts": """import type { ClockMap, Stamp } from "./types.ts";

export function compareStamp(a: Stamp, b: Stamp): number {
  if (a.ts !== b.ts) return a.ts < b.ts ? -1 : 1;
  // BUG: does not break ties by nodeId!
  return 0;
}

export class VectorClock {
  private readonly seqs: ClockMap;

  constructor(initial?: ClockMap) {
    this.seqs = { ...(initial ?? {}) };
  }

  get(nodeId: string): number {
    return this.seqs[nodeId] ?? 0;
  }

  increment(nodeId: string): number {
    const next = this.get(nodeId) + 1;
    this.seqs[nodeId] = next;
    return next;
  }

  merge(other: ClockMap): void {
    for (const [node, seq] of Object.entries(other)) {
      if (seq > this.get(node)) {
        this.seqs[node] = seq;
      }
    }
  }

  dominates(other: ClockMap): boolean {
    for (const [node, seq] of Object.entries(other)) {
      if (this.get(node) < seq) return false;
    }
    return true;
  }

  snapshot(): ClockMap {
    return { ...this.seqs };
  }
}
""",
    "src/lww_map.ts": """import { compareStamp, VectorClock } from "./clock.ts";
import type { ClockMap, DeltaPayload, MapEntry } from "./types.ts";

export class LwwMap {
  readonly nodeId: string;
  private localTs = 0;
  private readonly clock: VectorClock;
  private readonly entries = new Map<string, MapEntry>();

  constructor(nodeId: string, initialClock?: ClockMap, initialEntries?: MapEntry[]) {
    this.nodeId = nodeId;
    this.clock = new VectorClock(initialClock);
    if (initialEntries) {
      for (const e of initialEntries) {
        this.entries.set(e.key, { ...e, stamp: { ...e.stamp } });
        if (e.stamp.ts > this.localTs) this.localTs = e.stamp.ts;
      }
    }
  }

  set(key: string, value: unknown): MapEntry {
    this.localTs += 1;
    const originSeq = this.clock.increment(this.nodeId);
    const entry: MapEntry = {
      key,
      value,
      deleted: false,
      stamp: { ts: this.localTs, nodeId: this.nodeId },
      originSeq,
    };
    this.entries.set(key, entry);
    return entry;
  }

  delete(key: string): MapEntry {
    // BUG: deletes from map directly instead of storing a tombstone!
    this.localTs += 1;
    const originSeq = this.clock.increment(this.nodeId);
    this.entries.delete(key);
    return {
      key,
      value: undefined,
      deleted: true,
      stamp: { ts: this.localTs, nodeId: this.nodeId },
      originSeq,
    };
  }

  get(key: string): unknown {
    const e = this.entries.get(key);
    if (!e || e.deleted) return undefined;
    return e.value;
  }

  has(key: string): boolean {
    const e = this.entries.get(key);
    return Boolean(e && !e.deleted);
  }

  keys(): string[] {
    const out: string[] = [];
    for (const [k, e] of this.entries.entries()) {
      if (!e.deleted) out.push(k);
    }
    return out.sort();
  }

  rawEntries(): MapEntry[] {
    return Array.from(this.entries.values()).map((e) => ({ ...e, stamp: { ...e.stamp } }));
  }

  vectorClock(): ClockMap {
    return this.clock.snapshot();
  }

  merge(other: LwwMap): void {
    // BUG: blindly overwrites with other's entries regardless of stamp!
    for (const e of other.rawEntries()) {
      const cur = this.entries.get(e.key);
      if (!cur || compareStamp(cur.stamp, e.stamp) <= 0) {
        this.entries.set(e.key, e);
      }
    }
    this.clock.merge(other.vectorClock());
  }

  diffSince(remoteClock: ClockMap): DeltaPayload {
    // TODO: return only entries unseen by remoteClock.
    return { entries: [], clock: this.vectorClock() };
  }

  applyDelta(delta: DeltaPayload): void {
    // TODO: merge delta entries and delta clock cleanly.
    void delta;
  }

  compactTombstones(stableClock: ClockMap): number {
    // TODO: drop only tombstones causally observed by stableClock.
    void stableClock;
    return 0;
  }
}
""",
    "src/sync.ts": """import type { LwwMap } from "./lww_map.ts";
import type { DeltaPayload } from "./types.ts";

export function syncPair(a: LwwMap, b: LwwMap): { aToB: DeltaPayload; bToA: DeltaPayload } {
  const aToB = a.diffSince(b.vectorClock());
  const bToA = b.diffSince(a.vectorClock());
  b.applyDelta(aToB);
  a.applyDelta(bToA);
  return { aToB, bToA };
}
""",
    "src/gc.ts": """import type { ClockMap } from "./types.ts";

export function computeStableClock(clocks: ClockMap[]): ClockMap {
  if (clocks.length === 0) return {};
  const allNodes = new Set<string>();
  for (const c of clocks) {
    for (const k of Object.keys(c)) allNodes.add(k);
  }
  const stable: ClockMap = {};
  for (const node of allNodes) {
    let minSeq = Infinity;
    for (const c of clocks) {
      const v = c[node] ?? 0;
      if (v < minSeq) minSeq = v;
    }
    stable[node] = Number.isFinite(minSeq) ? minSeq : 0;
  }
  return stable;
}
""",
    "src/codec.ts": """import { LwwMap } from "./lww_map.ts";
import type { ClockMap, MapEntry } from "./types.ts";

interface SerializedReplica {
  clock: ClockMap;
  entries: MapEntry[];
}

export function serializeReplica(map: LwwMap): string {
  const payload: SerializedReplica = {
    clock: map.vectorClock(),
    entries: map.rawEntries(),
  };
  return JSON.stringify(payload);
}

export function deserializeReplica(raw: string, nodeId: string): LwwMap {
  const parsed = JSON.parse(raw) as SerializedReplica;
  return new LwwMap(nodeId, parsed.clock, parsed.entries);
}
""",
    "src/index.ts": """export { compareStamp, VectorClock } from "./clock.ts";
export { deserializeReplica, serializeReplica } from "./codec.ts";
export { computeStableClock } from "./gc.ts";
export { LwwMap } from "./lww_map.ts";
export { syncPair } from "./sync.ts";
export type { ClockMap, DeltaPayload, MapEntry, Stamp } from "./types.ts";
""",
    "test/smoke.test.ts": """import assert from "node:assert/strict";
import test from "node:test";
import { LwwMap } from "../src/index.ts";

test("smoke: local set and get", () => {
  const m = new LwwMap("n1");
  m.set("k", "v1");
  assert.equal(m.get("k"), "v1");
  assert.deepEqual(m.keys(), ["k"]);
});
""",
}

HIDDEN_GRADING_TEST = """import assert from "node:assert/strict";
import test from "node:test";
import {
  compareStamp,
  computeStableClock,
  deserializeReplica,
  LwwMap,
  serializeReplica,
  syncPair,
} from "../src/index.ts";

test("hidden 1: equal-timestamp tie-breaking is deterministic, commutative, associative, and idempotent", () => {
  assert.ok(compareStamp({ ts: 1, nodeId: "a" }, { ts: 1, nodeId: "b" }) < 0);
  assert.ok(compareStamp({ ts: 1, nodeId: "b" }, { ts: 1, nodeId: "a" }) > 0);
  assert.equal(compareStamp({ ts: 1, nodeId: "a" }, { ts: 1, nodeId: "a" }), 0);

  // Concurrent writes at ts=1 on 3 nodes -> node "c" must win regardless of merge order!
  const a1 = new LwwMap("a");
  const b1 = new LwwMap("b");
  const c1 = new LwwMap("c");
  a1.set("shared", "from-a");
  b1.set("shared", "from-b");
  c1.set("shared", "from-c");

  const ab = deserializeReplica(serializeReplica(a1), "m1");
  ab.merge(b1);
  ab.merge(c1);

  const cb = deserializeReplica(serializeReplica(c1), "m2");
  cb.merge(b1);
  cb.merge(a1);

  // Idempotency
  ab.merge(a1);
  ab.merge(b1);
  ab.merge(c1);

  assert.equal(ab.get("shared"), "from-c");
  assert.equal(cb.get("shared"), "from-c");
  assert.deepEqual(ab.keys(), cb.keys());
});

test("hidden 2: tombstones propagate across merge and never resurrect deleted keys", () => {
  const a = new LwwMap("a");
  const b = new LwwMap("b");
  a.set("x", 100);
  b.merge(a);
  assert.equal(b.get("x"), 100);

  // b deletes x at ts=2, then merges stale a (which still has x=100 at ts=1) -> must stay deleted!
  b.delete("x");
  assert.equal(b.has("x"), false);
  b.merge(a);
  assert.equal(b.has("x"), false);
  assert.equal(b.get("x"), undefined);

  // a merges b -> a also learns x is deleted!
  a.merge(b);
  assert.equal(a.has("x"), false);

  // Subsequent re-set on a at ts=3 resurrects cleanly with new value.
  a.set("x", 200);
  b.merge(a);
  assert.equal(b.get("x"), 200);
});

test("hidden 3: delta-state sync sends only unseen entries and converges identically to full merge", () => {
  const a = new LwwMap("a");
  const b = new LwwMap("b");
  a.set("k1", "v1");
  a.set("k2", "v2");
  const first = syncPair(a, b);
  assert.equal(first.aToB.entries.length, 2);
  assert.equal(first.bToA.entries.length, 0);
  assert.equal(b.get("k1"), "v1");
  assert.equal(b.get("k2"), "v2");

  // One new mutation on each side -> each delta must contain ONLY the 1 new entry!
  a.set("k3", "v3");
  b.delete("k1");
  const second = syncPair(a, b);
  assert.equal(second.aToB.entries.length, 1);
  assert.equal(second.aToB.entries[0].key, "k3");
  assert.equal(second.bToA.entries.length, 1);
  assert.equal(second.bToA.entries[0].key, "k1");

  assert.equal(a.has("k1"), false);
  assert.equal(b.has("k1"), false);
  assert.equal(a.get("k3"), "v3");
  assert.equal(b.get("k3"), "v3");

  // Re-syncing with no changes produces empty deltas!
  const third = syncPair(a, b);
  assert.equal(third.aToB.entries.length, 0);
  assert.equal(third.bToA.entries.length, 0);
});

test("hidden 4: causal tombstone GC removes only causally stable tombstones and keeps live keys", () => {
  const a = new LwwMap("a");
  const b = new LwwMap("b");
  const c = new LwwMap("c");

  a.set("keep", "alive");
  a.set("old_del", "bye");
  syncPair(a, b);
  syncPair(a, c);
  a.delete("old_del");
  // Sync a with b, but NOT yet with c!
  syncPair(a, b);

  // Stable clock across [a, b, c] has NOT observed a's delete yet -> GC must remove 0 tombstones!
  const stableBefore = computeStableClock([a.vectorClock(), b.vectorClock(), c.vectorClock()]);
  assert.equal(a.compactTombstones(stableBefore), 0);
  assert.equal(a.rawEntries().some((e) => e.key === "old_del" && e.deleted), true);

  // Now sync c -> all 3 replicas observed the delete -> GC removes the 1 tombstone, keeps "keep"!
  syncPair(a, c);
  const stableAfter = computeStableClock([a.vectorClock(), b.vectorClock(), c.vectorClock()]);
  assert.equal(a.compactTombstones(stableAfter), 1);
  assert.equal(a.rawEntries().some((e) => e.key === "old_del"), false);
  assert.equal(a.get("keep"), "alive");
});

test("hidden 5: JSON serialization round-trip preserves tombstones, stamps, and vector clock", () => {
  const a = new LwwMap("a");
  a.set("live", { nested: [1, 2, 3] });
  a.set("gone", "temp");
  a.delete("gone");

  const json = serializeReplica(a);
  const restored = deserializeReplica(json, "a");
  assert.deepEqual(restored.get("live"), { nested: [1, 2, 3] });
  assert.equal(restored.has("gone"), false);
  assert.deepEqual(restored.vectorClock(), a.vectorClock());
  assert.equal(restored.rawEntries().some((e) => e.key === "gone" && e.deleted), true);

  // Restored replica continues advancing monotonic ts above restored entries.
  const next = restored.set("after", true);
  assert.ok(next.stamp.ts > 3);
});
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "crdt_sync"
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

    return True, "pass (smoke + 5/5 hidden TS CRDT merge/delta/GC tests)"
