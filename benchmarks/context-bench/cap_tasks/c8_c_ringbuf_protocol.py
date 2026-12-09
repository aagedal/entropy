"""C8-c-ringbuf-protocol: Zero-dep C99 ring buffer & binary framing protocol (`gcc -Wall -Wextra -Werror`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "C99 ring buffer & binary varint framing protocol (gcc -Werror, hidden grading)",
    "writable": True,
    "min_max_steps": 55,
    "prompt": (
        "This C99 library (`ringproto`, built and tested via `make test` with `gcc -std=c99 -Wall -Wextra -Werror`) "
        "implements a byte ring buffer, unsigned LEB128 varint codec, and streaming binary frame parser. "
        "Implement and fix all four invariants cleanly across the C sources:\n"
        "1. **Wrap-around ring buffer (`src/ringbuf.c`)**: Fix `rb_write`, `rb_read`, `rb_peek`, and `rb_skip` "
        "so partial and multi-wrap reads/writes across the end of the backing array preserve exact FIFO byte "
        "order, never overflow `cap`, and keep `rb_len` / `rb_free` exact.\n"
        "2. **Unsigned LEB128 varint codec (`src/varint.c`)**: Implement `varint_encode_u32(uint32_t v, uint8_t *out, size_t out_cap)` "
        "(returning bytes written, or `0` if buffer too small) and `varint_decode_u32(const uint8_t *in, size_t in_len, uint32_t *out_val)` "
        "(returning bytes consumed `> 0`, `0` if truncated/incomplete, or `-1` on invalid/overflow > 5 bytes or 5th byte > `0x0F`).\n"
        "3. **Binary frame encoder & streaming parser (`src/frame.c`)**: Wire format is:\n"
        "   `[magic0=0xAA][magic1=0x55][type: u8][payload_len: varint u32][payload bytes][checksum: u8]`\n"
        "   where `checksum` is the XOR of `type`, all `payload_len` varint bytes, and all `payload` bytes. "
        "Implement `frame_encode(...)` and `frame_pop(RingBuf *rb, Frame *out, FrameStats *stats)`: "
        "scan/discard leading garbage bytes until magic `0xAA 0x55` (incrementing `stats->resync_bytes`), "
        "return `FRAME_NEED_MORE` without losing valid prefix bytes if truncated, return `FRAME_BAD_CHECKSUM` "
        "(and advance past the bad magic byte `0xAA` so resync can recover a subsequent valid frame, incrementing "
        "`stats->bad_checksums`) on checksum mismatch, and return `FRAME_OK` (incrementing `stats->frames_ok`) "
        "on a valid frame (reject payloads `> FRAME_MAX_PAYLOAD` as `FRAME_TOO_LARGE` and advance past `0xAA`).\n"
        "4. **Zero compiler warnings & stable public headers**: Keep the public types and struct layouts "
        "in `include/*.h` unchanged (do not add or rename fields on `RingBuf`, `Frame`, or `FrameStats`), "
        "and ensure the library builds cleanly under `gcc -std=c99 -Wall -Wextra -Werror`.\n\n"
        "Run `make test` to verify all tests pass, then summarize your changes."
    ),
}

FILES: dict[str, str] = {
    "Makefile": """CC := gcc
CFLAGS := -std=c99 -Wall -Wextra -Werror -O2 -Iinclude
SRCS := src/ringbuf.c src/varint.c src/frame.c

.PHONY: test clean

test: build/test_smoke
\t./build/test_smoke

build/test_smoke: $(SRCS) tests/test_smoke.c include/ringbuf.h include/varint.h include/frame.h
\tmkdir -p build
\t$(CC) $(CFLAGS) $(SRCS) tests/test_smoke.c -o build/test_smoke

clean:
\trm -rf build
""",
    "include/ringbuf.h": """#ifndef RINGBUF_H
#define RINGBUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t head;
    size_t len;
} RingBuf;

void rb_init(RingBuf *rb, uint8_t *storage, size_t cap);
size_t rb_len(const RingBuf *rb);
size_t rb_free(const RingBuf *rb);
size_t rb_write(RingBuf *rb, const uint8_t *src, size_t n);
size_t rb_peek(const RingBuf *rb, uint8_t *dst, size_t n);
size_t rb_skip(RingBuf *rb, size_t n);
size_t rb_read(RingBuf *rb, uint8_t *dst, size_t n);

#endif
""",
    "include/varint.h": """#ifndef VARINT_H
#define VARINT_H

#include <stddef.h>
#include <stdint.h>

/* Returns number of bytes written (1..5), or 0 if out_cap is insufficient. */
size_t varint_encode_u32(uint32_t value, uint8_t *out, size_t out_cap);

/* Returns >0 bytes consumed, 0 if input is truncated, or -1 if malformed/overflow. */
int varint_decode_u32(const uint8_t *in, size_t in_len, uint32_t *out_value);

#endif
""",
    "include/frame.h": """#ifndef FRAME_H
#define FRAME_H

#include <stddef.h>
#include <stdint.h>
#include "ringbuf.h"

#define FRAME_MAGIC_0 0xAAu
#define FRAME_MAGIC_1 0x55u
#define FRAME_MAX_PAYLOAD 256u

typedef enum {
    FRAME_OK = 0,
    FRAME_NEED_MORE = 1,
    FRAME_BAD_CHECKSUM = 2,
    FRAME_TOO_LARGE = 3
} FrameStatus;

typedef struct {
    uint8_t type;
    uint32_t payload_len;
    uint8_t payload[FRAME_MAX_PAYLOAD];
} Frame;

typedef struct {
    uint32_t frames_ok;
    uint32_t bad_checksums;
    uint32_t resync_bytes;
} FrameStats;

/* Returns encoded byte length, or 0 on error (payload too large or out_cap too small). */
size_t frame_encode(uint8_t type, const uint8_t *payload, uint32_t payload_len,
                    uint8_t *out, size_t out_cap);

/* Pops next frame from streaming ring buffer, updating stats if non-NULL. */
FrameStatus frame_pop(RingBuf *rb, Frame *out, FrameStats *stats);

#endif
""",
    "src/ringbuf.c": """#include "ringbuf.h"
#include <string.h>

void rb_init(RingBuf *rb, uint8_t *storage, size_t cap) {
    rb->buf = storage;
    rb->cap = cap;
    rb->head = 0;
    rb->len = 0;
}

size_t rb_len(const RingBuf *rb) {
    return rb->len;
}

size_t rb_free(const RingBuf *rb) {
    return rb->cap - rb->len;
}

size_t rb_write(RingBuf *rb, const uint8_t *src, size_t n) {
    size_t avail = rb_free(rb);
    if (n > avail) n = avail;
    /* BUG: linear memcpy ignores wrap-around when tail + n > cap! */
    size_t tail = (rb->head + rb->len) % rb->cap;
    size_t to_end = rb->cap - tail;
    if (n > to_end) n = to_end;
    memcpy(rb->buf + tail, src, n);
    rb->len += n;
    return n;
}

size_t rb_peek(const RingBuf *rb, uint8_t *dst, size_t n) {
    if (n > rb->len) n = rb->len;
    /* BUG: ignores wrap-around when head + n > cap! */
    size_t to_end = rb->cap - rb->head;
    if (n > to_end) n = to_end;
    memcpy(dst, rb->buf + rb->head, n);
    return n;
}

size_t rb_skip(RingBuf *rb, size_t n) {
    if (n > rb->len) n = rb->len;
    rb->head = (rb->head + n) % rb->cap;
    rb->len -= n;
    return n;
}

size_t rb_read(RingBuf *rb, uint8_t *dst, size_t n) {
    size_t got = rb_peek(rb, dst, n);
    rb_skip(rb, got);
    return got;
}
""",
    "src/varint.c": """#include "varint.h"

size_t varint_encode_u32(uint32_t value, uint8_t *out, size_t out_cap) {
    /* TODO: implement unsigned LEB128 encoding. */
    if (out_cap == 0) return 0;
    out[0] = (uint8_t)(value & 0x7Fu);
    return 1;
}

int varint_decode_u32(const uint8_t *in, size_t in_len, uint32_t *out_value) {
    /* TODO: implement unsigned LEB128 decoding with truncation & overflow checks. */
    if (in_len == 0) return 0;
    *out_value = in[0];
    return 1;
}
""",
    "src/frame.c": """#include "frame.h"
#include <string.h>
#include "varint.h"

size_t frame_encode(uint8_t type, const uint8_t *payload, uint32_t payload_len,
                    uint8_t *out, size_t out_cap) {
    (void)type;
    (void)payload;
    (void)payload_len;
    (void)out;
    (void)out_cap;
    /* TODO: implement binary frame encoder. */
    return 0;
}

FrameStatus frame_pop(RingBuf *rb, Frame *out, FrameStats *stats) {
    (void)rb;
    (void)out;
    (void)stats;
    /* TODO: implement streaming binary frame parser with resync and XOR checksum. */
    return FRAME_NEED_MORE;
}
""",
    "tests/test_smoke.c": """#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "frame.h"
#include "ringbuf.h"
#include "varint.h"

int main(void) {
    uint8_t storage[32];
    RingBuf rb;
    rb_init(&rb, storage, sizeof(storage));
    const uint8_t msg[] = "hello";
    assert(rb_write(&rb, msg, 5) == 5);
    uint8_t out[8] = {0};
    assert(rb_read(&rb, out, 5) == 5);
    assert(memcmp(out, "hello", 5) == 0);
    printf("smoke ok\\n");
    return 0;
}
""",
}

HIDDEN_GRADING_TEST = """#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "frame.h"
#include "ringbuf.h"
#include "varint.h"

static void test_hidden_1_ringbuf_wraparound(void) {
    uint8_t storage[10];
    RingBuf rb;
    rb_init(&rb, storage, sizeof(storage));

    const uint8_t a[] = {1, 2, 3, 4, 5, 6, 7};
    assert(rb_write(&rb, a, 7) == 7);
    uint8_t tmp[10] = {0};
    assert(rb_read(&rb, tmp, 5) == 5);
    assert(tmp[0] == 1 && tmp[4] == 5);
    assert(rb_len(&rb) == 2 && rb_free(&rb) == 8);

    /* Write 8 bytes across the end of the 10-byte buffer (tail=7 -> wraps around!). */
    const uint8_t b[] = {8, 9, 10, 11, 12, 13, 14, 15};
    assert(rb_write(&rb, b, 8) == 8);
    assert(rb_len(&rb) == 10 && rb_free(&rb) == 0);

    uint8_t peeked[10] = {0};
    assert(rb_peek(&rb, peeked, 10) == 10);
    for (int i = 0; i < 10; i++) {
        assert(peeked[i] == (uint8_t)(6 + i));
    }
    uint8_t read_all[10] = {0};
    assert(rb_read(&rb, read_all, 10) == 10);
    assert(memcmp(peeked, read_all, 10) == 0);
    assert(rb_len(&rb) == 0 && rb_free(&rb) == 10);
}

static void test_hidden_2_varint_roundtrip_and_overflow(void) {
    const uint32_t vals[] = {0u, 1u, 127u, 128u, 16383u, 16384u, 2097151u, 268435455u, 0xFFFFFFFFu};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        uint8_t buf[5] = {0};
        size_t n = varint_encode_u32(vals[i], buf, sizeof(buf));
        assert(n >= 1 && n <= 5);
        uint32_t dec = 0;
        int consumed = varint_decode_u32(buf, n, &dec);
        assert(consumed == (int)n);
        assert(dec == vals[i]);
        if (n > 1) {
            /* Truncated input returns 0. */
            assert(varint_decode_u32(buf, n - 1, &dec) == 0);
            /* Insufficient encode cap returns 0. */
            assert(varint_encode_u32(vals[i], buf, n - 1) == 0);
        }
    }
    /* Overflow: 5th byte > 0x0F or 6 continuation bytes must return -1. */
    const uint8_t bad_5th[] = {0x80, 0x80, 0x80, 0x80, 0x10};
    uint32_t out = 0;
    assert(varint_decode_u32(bad_5th, sizeof(bad_5th), &out) == -1);
    const uint8_t too_long[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    assert(varint_decode_u32(too_long, sizeof(too_long), &out) == -1);
}

static void test_hidden_3_streaming_chunks_and_multibyte_varint_payload(void) {
    uint8_t payload[200];
    for (int i = 0; i < 200; i++) payload[i] = (uint8_t)((i * 37) & 0xFF);
    uint8_t wire[256];
    size_t wlen = frame_encode(0x42, payload, 200, wire, sizeof(wire));
    /* magic(2) + type(1) + varint(200 -> 2 bytes) + payload(200) + csum(1) = 206 */
    assert(wlen == 206);

    uint8_t storage[256];
    RingBuf rb;
    rb_init(&rb, storage, sizeof(storage));
    FrameStats stats = {0, 0, 0};
    Frame fr;

    /* Feed 7 bytes at a time; must return FRAME_NEED_MORE until final byte arrives! */
    size_t pos = 0;
    while (pos < wlen) {
        size_t chunk = (wlen - pos < 7) ? (wlen - pos) : 7;
        assert(rb_write(&rb, wire + pos, chunk) == chunk);
        pos += chunk;
        FrameStatus st = frame_pop(&rb, &fr, &stats);
        if (pos < wlen) {
            assert(st == FRAME_NEED_MORE);
        } else {
            assert(st == FRAME_OK);
            assert(fr.type == 0x42);
            assert(fr.payload_len == 200);
            assert(memcmp(fr.payload, payload, 200) == 0);
        }
    }
    assert(stats.frames_ok == 1);
    assert(stats.bad_checksums == 0);
    assert(rb_len(&rb) == 0);
}

static void test_hidden_4_garbage_resync_and_bad_checksum_recovery(void) {
    uint8_t f1[64], f2[64];
    const uint8_t p1[] = "alpha";
    const uint8_t p2[] = "bravo";
    size_t n1 = frame_encode(1, p1, 5, f1, sizeof(f1));
    size_t n2 = frame_encode(2, p2, 5, f2, sizeof(f2));
    assert(n1 > 0 && n2 > 0);
    /* Corrupt f1's checksum byte. */
    f1[n1 - 1] ^= 0xFFu;

    uint8_t storage[256];
    RingBuf rb;
    rb_init(&rb, storage, sizeof(storage));
    /* Leading noise including a lone 0xAA byte before f1, then valid f2! */
    const uint8_t noise[] = {0x00, 0x11, 0xAA, 0x22, 0x33};
    rb_write(&rb, noise, sizeof(noise));
    rb_write(&rb, f1, n1);
    rb_write(&rb, f2, n2);

    FrameStats stats = {0, 0, 0};
    Frame fr;
    assert(frame_pop(&rb, &fr, &stats) == FRAME_BAD_CHECKSUM);
    assert(stats.bad_checksums == 1);
    assert(stats.resync_bytes >= sizeof(noise));

    assert(frame_pop(&rb, &fr, &stats) == FRAME_OK);
    assert(fr.type == 2);
    assert(fr.payload_len == 5);
    assert(memcmp(fr.payload, "bravo", 5) == 0);
    assert(stats.frames_ok == 1);
}

static void test_hidden_5_too_large_and_empty_payload(void) {
    /* Encode must reject > FRAME_MAX_PAYLOAD and accept 0-byte payload. */
    uint8_t wire[32];
    uint8_t dummy[4] = {0};
    assert(frame_encode(1, dummy, FRAME_MAX_PAYLOAD + 1, wire, sizeof(wire)) == 0);
    size_t zlen = frame_encode(9, NULL, 0, wire, sizeof(wire));
    assert(zlen == 5); /* AA 55 09 00 csum */

    /* Stream containing an oversized header (payload_len = 300) followed by valid empty frame. */
    uint8_t oversized[] = {0xAA, 0x55, 0x01, 0xAC, 0x02}; /* varint 300 = 0xAC 0x02 */
    uint8_t storage[64];
    RingBuf rb;
    rb_init(&rb, storage, sizeof(storage));
    rb_write(&rb, oversized, sizeof(oversized));
    rb_write(&rb, wire, zlen);

    FrameStats stats = {0, 0, 0};
    Frame fr;
    assert(frame_pop(&rb, &fr, &stats) == FRAME_TOO_LARGE);
    assert(frame_pop(&rb, &fr, &stats) == FRAME_OK);
    assert(fr.type == 9 && fr.payload_len == 0);
    assert(stats.frames_ok == 1);
}

int main(void) {
    test_hidden_1_ringbuf_wraparound();
    test_hidden_2_varint_roundtrip_and_overflow();
    test_hidden_3_streaming_chunks_and_multibyte_varint_payload();
    test_hidden_4_garbage_resync_and_bad_checksum_recovery();
    test_hidden_5_too_large_and_empty_payload();
    printf("ALL 5 HIDDEN C TESTS PASSED\\n");
    return 0;
}
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "ringproto"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    del target_dir
    hidden_c = workspace / "tests" / "test_hidden_grading.c"
    hidden_c.parent.mkdir(parents=True, exist_ok=True)
    hidden_c.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    hidden_bin = workspace / "build" / "test_hidden_grading"
    hidden_bin.parent.mkdir(parents=True, exist_ok=True)

    # First run smoke test via make test
    try:
        smoke = subprocess.run(
            ["make", "test"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        return False, "make binary not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "make test timed out"
    if smoke.returncode != 0:
        tail = (smoke.stdout + "\n" + smoke.stderr).strip().splitlines()[-6:]
        return False, "make test failed: " + " | ".join(tail)[:220]

    # Compile and run hidden grader under strict -Wall -Wextra -Werror
    compile_cmd = [
        "gcc",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-Iinclude",
        "src/ringbuf.c",
        "src/varint.c",
        "src/frame.c",
        "tests/test_hidden_grading.c",
        "-o",
        str(hidden_bin),
    ]
    try:
        comp = subprocess.run(compile_cmd, cwd=str(workspace), capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return False, "gcc binary not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "hidden gcc build timed out"
    if comp.returncode != 0:
        tail = (comp.stdout + "\n" + comp.stderr).strip().splitlines()[-6:]
        return False, "hidden gcc build failed: " + " | ".join(tail)[:220]

    try:
        run = subprocess.run([str(hidden_bin)], cwd=str(workspace), capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return False, "hidden C test timed out"
    if run.returncode != 0 or "ALL 5 HIDDEN C TESTS PASSED" not in run.stdout:
        tail = (run.stdout + "\n" + run.stderr).strip().splitlines()[-6:]
        return False, "hidden C tests failed: " + " | ".join(tail)[:220]
    return True, "pass (make test + 5/5 hidden C99 ringbuf/frame tests)"
