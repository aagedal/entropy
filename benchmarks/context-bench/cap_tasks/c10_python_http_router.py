"""C10-python-http-router: Zero-dep radix HTTP router & composable middleware stack (Python 3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCENARIO_META = {
    "title": "Radix HTTP router & middleware onion stack (Python 3, hidden grading)",
    "writable": True,
    "min_max_steps": 40,
    "prompt": (
        "This zero-dependency Python 3 package (`routekit`, run via `python3 -m unittest`) implements "
        "a structured HTTP request/response router with path parameters, wildcards, route groups, and "
        "composable middleware. Implement and fix all five invariants cleanly across the package:\n"
        "1. **Route matching & strict priority (`router.py`)**: Support static segments (`/users/me`), "
        "named parameters (`/users/:id/posts/:post_id`), and trailing wildcards (`/files/*filepath`, "
        "matching one or more remaining segments joined by `/`, URL-decoded). When multiple patterns could "
        "match the same path, ALWAYS prefer **static > param > wildcard** at each segment regardless of "
        "registration order! Normalize trailing slashes consistently (`/users/` matches `/users`, except `/`).\n"
        "2. **Method dispatch, `HEAD` fallback, and `405 Method Not Allowed` (`router.py`)**: "
        "If a path matches one or more routes for OTHER HTTP methods, return status `405` with an `Allow` "
        "header listing all allowed methods sorted alphabetically and comma+space separated (e.g. `DELETE, GET, HEAD, POST`). "
        "Registering a `GET` handler automatically supports `HEAD` (unless an explicit `HEAD` route is registered), "
        "returning the same status/headers with an empty body (`\"\"`). Unmatched paths return `404`.\n"
        "3. **Composable middleware onion order (`middleware.py` + `router.py`)**: "
        "`router.use(mw)` registers middleware `(req, next_fn) -> Response` executed in registration order "
        "on the way in and reverse order on the way out (outermost registered first). Middleware MUST also "
        "wrap `404`/`405` responses and be able to catch exceptions raised by downstream middleware/handlers "
        "(uncaught handler exceptions outside middleware convert to `500` Response).\n"
        "4. **Route groups / prefixes (`router.py`)**: `router.group(prefix, middlewares=[...])` mounts "
        "sub-routes with joined prefix paths and group-scoped middleware that runs ONLY for routes in that group "
        "(after global middleware, before the route handler).\n"
        "5. **Case-insensitive headers & query parsing (`http_types.py`)**: `Request.header(name)` and "
        "`Response.header(name)` lookups must be case-insensitive, and `Request.from_raw(method, full_path, headers, body)` "
        "must parse URL-encoded query strings into `req.query: dict[str, list[str]]` while separating the clean path.\n\n"
        "Ensure `python3 -m unittest -v` passes and summarize your changes."
    ),
}

FILES: dict[str, str] = {
    "routekit/__init__.py": """from .http_types import Request, Response
from .router import RouteGroup, Router

__all__ = ["Request", "Response", "RouteGroup", "Router"]
""",
    "routekit/http_types.py": """from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    query: dict[str, list[str]] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    body: str = ""

    @classmethod
    def from_raw(
        cls,
        method: str,
        full_path: str,
        headers: dict[str, str] | None = None,
        body: str = "",
    ) -> "Request":
        # TODO: split query string, parse URL-encoded query params into dict[str, list[str]].
        return cls(
            method=method.upper(),
            path=full_path,
            headers=dict(headers or {}),
            query={},
            params={},
            body=body,
        )

    def header(self, name: str, default: str | None = None) -> str | None:
        # BUG: case-sensitive lookup!
        return self.headers.get(name, default)


@dataclass
class Response:
    status: int = 200
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def header(self, name: str, default: str | None = None) -> str | None:
        # BUG: case-sensitive lookup!
        return self.headers.get(name, default)

    def set_header(self, name: str, value: str) -> None:
        self.headers[name] = value
""",
    "routekit/middleware.py": """from __future__ import annotations

from typing import Callable

from .http_types import Request, Response

HandlerFn = Callable[[Request], Response]
MiddlewareFn = Callable[[Request, HandlerFn], Response]


def compose_middleware(middlewares: list[MiddlewareFn], terminal: HandlerFn) -> HandlerFn:
    \"\"\"Wraps terminal handler in middleware onion (first registered runs outermost).\"\"\"
    # TODO: compose middlewares cleanly without mutating the input list.
    return terminal
""",
    "routekit/router.py": """from __future__ import annotations

from dataclasses import dataclass, field

from .http_types import Request, Response
from .middleware import HandlerFn, MiddlewareFn, compose_middleware


@dataclass
class _RouteEntry:
    method: str
    pattern: str
    handler: HandlerFn
    middlewares: list[MiddlewareFn] = field(default_factory=list)


class RouteGroup:
    def __init__(self, router: "Router", prefix: str, middlewares: list[MiddlewareFn] | None = None) -> None:
        self._router = router
        self._prefix = prefix.rstrip("/")
        self._middlewares = list(middlewares or [])

    def route(self, method: str, path: str, handler: HandlerFn) -> None:
        joined = self._prefix + "/" + path.lstrip("/") if path != "/" else (self._prefix or "/")
        self._router._add_route(method, joined, handler, list(self._middlewares))

    def get(self, path: str, handler: HandlerFn) -> None:
        self.route("GET", path, handler)

    def post(self, path: str, handler: HandlerFn) -> None:
        self.route("POST", path, handler)

    def delete(self, path: str, handler: HandlerFn) -> None:
        self.route("DELETE", path, handler)


class Router:
    def __init__(self) -> None:
        self._routes: list[_RouteEntry] = []
        self._middlewares: list[MiddlewareFn] = []

    def use(self, mw: MiddlewareFn) -> None:
        self._middlewares.append(mw)

    def group(self, prefix: str, middlewares: list[MiddlewareFn] | None = None) -> RouteGroup:
        return RouteGroup(self, prefix, middlewares)

    def _add_route(
        self,
        method: str,
        pattern: str,
        handler: HandlerFn,
        group_mws: list[MiddlewareFn] | None = None,
    ) -> None:
        self._routes.append(_RouteEntry(method.upper(), pattern, handler, list(group_mws or [])))

    def route(self, method: str, pattern: str, handler: HandlerFn) -> None:
        self._add_route(method, pattern, handler)

    def get(self, pattern: str, handler: HandlerFn) -> None:
        self.route("GET", pattern, handler)

    def post(self, pattern: str, handler: HandlerFn) -> None:
        self.route("POST", pattern, handler)

    def delete(self, pattern: str, handler: HandlerFn) -> None:
        self.route("DELETE", pattern, handler)

    def handle(self, req: Request) -> Response:
        \"\"\"Dispatches req through global middleware, route matching, group middleware, and handler.\"\"\"
        # Naive stub: exact static match only, no params/wildcards/priority/405/HEAD/middleware.
        for r in self._routes:
            if r.method == req.method.upper() and r.pattern == req.path:
                return r.handler(req)
        return Response(status=404, body="not found")
""",
    "tests/__init__.py": "",
    "tests/test_smoke.py": """from __future__ import annotations

import unittest

from routekit import Request, Response, Router


class SmokeTests(unittest.TestCase):
    def test_static_route_smoke(self) -> None:
        router = Router()
        router.get("/health", lambda _req: Response(200, "ok"))
        res = router.handle(Request.from_raw("GET", "/health"))
        self.assertEqual(res.status, 200)
        self.assertEqual(res.body, "ok")


if __name__ == "__main__":
    unittest.main()
""",
}

HIDDEN_GRADING_TEST = """from __future__ import annotations

import unittest

from routekit import Request, Response, Router


class HiddenRouterTests(unittest.TestCase):
    def test_hidden_1_priority_static_over_param_over_wildcard_and_trailing_slash(self) -> None:
        router = Router()
        # Register in WORST order: wildcard first, param second, static last!
        router.get("/files/*filepath", lambda r: Response(200, f"wild:{r.params['filepath']}"))
        router.get("/users/:id", lambda r: Response(200, f"param:{r.params['id']}"))
        router.get("/users/me", lambda _r: Response(200, "static:me"))
        router.get("/users/:id/posts/:post_id", lambda r: Response(200, f"{r.params['id']}:{r.params['post_id']}"))
        router.get("/files/latest", lambda _r: Response(200, "static:latest"))

        self.assertEqual(router.handle(Request.from_raw("GET", "/users/me")).body, "static:me")
        self.assertEqual(router.handle(Request.from_raw("GET", "/users/me/")).body, "static:me")
        self.assertEqual(router.handle(Request.from_raw("GET", "/users/42/")).body, "param:42")
        self.assertEqual(router.handle(Request.from_raw("GET", "/users/7/posts/99")).body, "7:99")
        self.assertEqual(router.handle(Request.from_raw("GET", "/files/latest")).body, "static:latest")
        self.assertEqual(
            router.handle(Request.from_raw("GET", "/files/docs/2026/my%20spec.pdf")).body,
            "wild:docs/2026/my spec.pdf",
        )

    def test_hidden_2_head_fallback_and_405_allow_header(self) -> None:
        router = Router()
        router.post("/items/:id", lambda r: Response(201, f"created:{r.params['id']}"))
        router.get("/items/:id", lambda r: Response(200, f"body:{r.params['id']}", {"X-Item": r.params["id"]}))

        head_res = router.handle(Request.from_raw("HEAD", "/items/55"))
        self.assertEqual(head_res.status, 200)
        self.assertEqual(head_res.body, "")
        self.assertEqual(head_res.header("x-item"), "55")

        bad = router.handle(Request.from_raw("DELETE", "/items/55"))
        self.assertEqual(bad.status, 405)
        self.assertEqual(bad.header("allow"), "GET, HEAD, POST")

        miss = router.handle(Request.from_raw("GET", "/nope/path"))
        self.assertEqual(miss.status, 404)

    def test_hidden_3_middleware_onion_order_wraps_errors_and_404(self) -> None:
        trace: list[str] = []
        router = Router()

        def mw1(req: Request, nxt):
            trace.append("mw1:in")
            res = nxt(req)
            trace.append("mw1:out")
            res.set_header("X-Outer", "1")
            return res

        def mw2(req: Request, nxt):
            trace.append("mw2:in")
            try:
                res = nxt(req)
            except ValueError as exc:
                trace.append("mw2:caught")
                return Response(400, f"caught:{exc}")
            trace.append("mw2:out")
            return res

        router.use(mw1)
        router.use(mw2)
        router.get("/ok", lambda _r: (trace.append("handler"), Response(200, "ok"))[1])
        router.get("/bad", lambda _r: (_ for _ in ()).throw(ValueError("bad input")))
        router.get("/crash", lambda _r: (_ for _ in ()).throw(RuntimeError("boom")))

        r1 = router.handle(Request.from_raw("GET", "/ok"))
        self.assertEqual(r1.status, 200)
        self.assertEqual(r1.header("x-outer"), "1")
        self.assertEqual(trace, ["mw1:in", "mw2:in", "handler", "mw2:out", "mw1:out"])

        trace.clear()
        r2 = router.handle(Request.from_raw("GET", "/bad"))
        self.assertEqual(r2.status, 400)
        self.assertEqual(r2.body, "caught:bad input")
        self.assertEqual(r2.header("x-outer"), "1")

        # Unhandled exception -> 500
        r3 = router.handle(Request.from_raw("GET", "/crash"))
        self.assertEqual(r3.status, 500)

        # Global middleware wraps 404 too
        r4 = router.handle(Request.from_raw("GET", "/missing"))
        self.assertEqual(r4.status, 404)
        self.assertEqual(r4.header("x-outer"), "1")

    def test_hidden_4_route_groups_scope_middleware_and_prefix(self) -> None:
        order: list[str] = []
        router = Router()

        def global_mw(req: Request, nxt):
            order.append("global")
            return nxt(req)

        def admin_mw(req: Request, nxt):
            order.append("admin")
            if req.header("x-admin-token") != "secret":
                return Response(403, "forbidden")
            return nxt(req)

        router.use(global_mw)
        router.get("/public", lambda _r: (order.append("public"), Response(200, "pub"))[1])
        admin = router.group("/admin", middlewares=[admin_mw])
        admin.get("/users/:id", lambda r: (order.append("admin-user"), Response(200, r.params["id"]))[1])

        r_pub = router.handle(Request.from_raw("GET", "/public"))
        self.assertEqual(r_pub.status, 200)
        self.assertEqual(order, ["global", "public"])

        order.clear()
        r_deny = router.handle(Request.from_raw("GET", "/admin/users/9"))
        self.assertEqual(r_deny.status, 403)
        self.assertEqual(order, ["global", "admin"])

        order.clear()
        r_ok = router.handle(Request.from_raw("GET", "/admin/users/9", headers={"X-Admin-Token": "secret"}))
        self.assertEqual(r_ok.status, 200)
        self.assertEqual(r_ok.body, "9")
        self.assertEqual(order, ["global", "admin", "admin-user"])

    def test_hidden_5_case_insensitive_headers_and_query_string_parsing(self) -> None:
        req = Request.from_raw(
            "get",
            "/search?q=hello+world&tag=rust&tag=kv%20cache",
            headers={"Content-Type": "application/json", "X-Request-ID": "abc-123"},
        )
        self.assertEqual(req.method, "GET")
        self.assertEqual(req.path, "/search")
        self.assertEqual(req.header("content-type"), "application/json")
        self.assertEqual(req.header("x-request-id"), "abc-123")
        self.assertEqual(req.query, {"q": ["hello world"], "tag": ["rust", "kv cache"]})


if __name__ == "__main__":
    unittest.main()
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "routekit"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    del target_dir
    hidden_path = workspace / "tests" / "test_hidden_grading.py"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "unittest verification timed out"
    out = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        tail = [line for line in out.strip().splitlines() if line.strip()][-8:]
        return False, "hidden/smoke tests failed: " + " | ".join(tail)[:220]
    if "test_hidden_5_case_insensitive_headers_and_query_string_parsing" not in out:
        return False, "hidden grading tests did not execute"
    return True, "pass (smoke + 5/5 hidden Python HTTP router tests)"
