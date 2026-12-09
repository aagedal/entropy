"""C6-python-sqlite-migrations: Transactional SQLite migration runner & double-entry ledger (Python 3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCENARIO_META = {
    "title": "Transactional SQLite migration & ledger engine (Python 3, hidden grading)",
    "writable": True,
    "min_max_steps": 40,
    "prompt": (
        "This Python 3 package (`ledgermig`, zero external deps, run via `python3 -m unittest`) "
        "implements a SQLite schema migration runner and double-entry accounting ledger. "
        "Implement and fix all five invariants cleanly across the package:\n"
        "1. **Ordered transactional migrations (`migrator.py`)**: Discover SQL migration files named "
        "`NNNN_name.sql` sorted by numeric version (`int(prefix)`), compute each file's SHA-256 hex "
        "checksum, and apply pending migrations in ascending order. Each migration must execute "
        "atomically inside a transaction (`BEGIN` / `COMMIT`, `ROLLBACK` on any SQL error so a failed "
        "migration leaves zero partial tables/rows and is NOT recorded in `schema_migrations`).\n"
        "2. **Idempotency & checksum drift detection (`migrator.py`)**: Re-running `apply_all()` on "
        "an up-to-date DB applies 0 migrations. If an already-applied migration's file content on disk "
        "has changed (checksum mismatch), raise `ChecksumMismatchError` naming the version WITHOUT "
        "applying any further migrations.\n"
        "3. **Double-entry ledger (`ledger.py`)**: `Ledger.post_entry(reference, lines)` accepts "
        "`lines: list[tuple[str, int]]` of `(account_code, amount_cents)` (positive = debit, "
        "negative = credit). Reject empty lines, fewer than 2 lines, zero-amount lines, non-zero "
        "sum (must sum to exactly `0`), duplicate `reference`, or unknown `account_code` with "
        "`LedgerError` atomically (rolling back any partial inserts). Implement `balance(account_code)` "
        "and `trial_balance()` returning `{account_code: balance_cents}` for all accounts.\n"
        "4. **Rollback to target version (`migrator.py`)**: Support optional `-- Down` section inside "
        "migration `.sql` files (delimited by a line `-- Down` separating up-SQL and down-SQL). "
        "`rollback_to(target_version)` rolls back applied migrations with `version > target_version` "
        "in descending version order atomically, removing their rows from `schema_migrations`. Raise "
        "`MigrationError` if a required migration lacks a `-- Down` section.\n"
        "5. **Dry-run status & CLI (`cli.py` + `migrator.py`)**: Implement `status()` returning "
        "`{\"applied\": [...], \"pending\": [...], \"drifted\": [...]}` (sorted version ints) and "
        "`cli.py` supporting `--db PATH --migrations DIR --status --json` printing valid JSON to stdout "
        "without mutating the database.\n\n"
        "Ensure `python3 -m unittest -v` passes and summarize your changes."
    ),
}

FILES: dict[str, str] = {
    "ledgermig/__init__.py": """from .errors import ChecksumMismatchError, LedgerError, MigrationError
from .ledger import Ledger
from .migrator import Migration, MigrationReport, Migrator

__all__ = [
    "ChecksumMismatchError",
    "Ledger",
    "LedgerError",
    "Migration",
    "MigrationError",
    "MigrationReport",
    "Migrator",
]
""",
    "ledgermig/errors.py": """from __future__ import annotations


class MigrationError(RuntimeError):
    \"\"\"Raised when a migration cannot be parsed, applied, or rolled back.\"\"\"


class ChecksumMismatchError(MigrationError):
    \"\"\"Raised when an already-applied migration's SQL changed on disk.\"\"\"


class LedgerError(ValueError):
    \"\"\"Raised when a double-entry ledger invariant is violated.\"\"\"
""",
    "ledgermig/parser.py": """from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import MigrationError

FILENAME_RE = re.compile(r"^(\\d+)_([a-zA-Z0-9_-]+)\\.sql$")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    path: Path
    up_sql: str
    down_sql: str | None
    checksum: str


def parse_migration_file(path: Path) -> Migration:
    match = FILENAME_RE.match(path.name)
    if not match:
        raise MigrationError(f"invalid migration filename: {path.name}")
    version = int(match.group(1))
    name = match.group(2)
    raw = path.read_text(encoding="utf-8")
    checksum = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # TODO: split optional `-- Down` section cleanly into (up_sql, down_sql).
    return Migration(
        version=version,
        name=name,
        path=path,
        up_sql=raw.strip(),
        down_sql=None,
        checksum=checksum,
    )


def discover_migrations(migrations_dir: Path) -> list[Migration]:
    if not migrations_dir.is_dir():
        raise MigrationError(f"migrations directory not found: {migrations_dir}")
    found: list[Migration] = []
    seen_versions: set[int] = set()
    for path in sorted(migrations_dir.iterdir()):
        if not path.is_file() or path.suffix != ".sql":
            continue
        mig = parse_migration_file(path)
        if mig.version in seen_versions:
            raise MigrationError(f"duplicate migration version: {mig.version}")
        seen_versions.add(mig.version)
        found.append(mig)
    found.sort(key=lambda m: m.version)
    return found
""",
    "ledgermig/migrator.py": """from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ChecksumMismatchError, MigrationError
from .parser import Migration, discover_migrations


@dataclass
class MigrationReport:
    applied: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)


class Migrator:
    def __init__(self, db_path: Path | str, migrations_dir: Path | str) -> None:
        self.db_path = Path(db_path)
        self.migrations_dir = Path(migrations_dir)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None lets us manage explicit BEGIN / COMMIT / ROLLBACK transactions.
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _ensure_meta_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            \"\"\"
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                checksum TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            \"\"\"
        )

    def apply_all(self) -> MigrationReport:
        \"\"\"Applies all pending migrations in ascending version order.\"\"\"
        # TODO: verify checksums of applied migrations, apply pending atomically, record metadata.
        migrations = discover_migrations(self.migrations_dir)
        report = MigrationReport()
        with self._connect() as conn:
            self._ensure_meta_table(conn)
            for mig in migrations:
                # Buggy naive execution: no transaction, no checksum check, no idempotency.
                conn.executescript(mig.up_sql)
                report.applied.append(mig.version)
        return report

    def rollback_to(self, target_version: int) -> list[int]:
        \"\"\"Rolls back applied migrations with version > target_version in descending order.\"\"\"
        raise NotImplementedError("rollback_to not yet implemented")

    def status(self) -> dict[str, list[int]]:
        \"\"\"Returns {'applied': [...], 'pending': [...], 'drifted': [...]} without mutating DB.\"\"\"
        raise NotImplementedError("status not yet implemented")
""",
    "ledgermig/ledger.py": """from __future__ import annotations

import sqlite3
from pathlib import Path

from .errors import LedgerError


class Ledger:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def create_account(self, code: str, name: str) -> None:
        if not code or not code.strip():
            raise LedgerError("account code must be non-empty")
        with self._connect() as conn:
            try:
                conn.execute("BEGIN")
                conn.execute(
                    "INSERT INTO accounts (code, name) VALUES (?, ?)",
                    (code.strip(), name.strip()),
                )
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                conn.execute("ROLLBACK")
                raise LedgerError(str(exc)) from exc

    def post_entry(self, reference: str, lines: list[tuple[str, int]]) -> int:
        \"\"\"Posts a balanced double-entry journal entry atomically and returns its entry id.\"\"\"
        # TODO: enforce all double-entry invariants atomically.
        raise NotImplementedError("post_entry not yet implemented")

    def balance(self, account_code: str) -> int:
        \"\"\"Returns current integer cent balance for account_code (raises LedgerError if unknown).\"\"\"
        raise NotImplementedError("balance not yet implemented")

    def trial_balance(self) -> dict[str, int]:
        \"\"\"Returns {account_code: balance_cents} for every account.\"\"\"
        raise NotImplementedError("trial_balance not yet implemented")
""",
    "ledgermig/cli.py": """from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .migrator import Migrator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledgermig")
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--migrations", required=True, type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    mig = Migrator(args.db, args.migrations)
    if args.status:
        data = mig.status()
        if args.as_json:
            print(json.dumps(data))
        else:
            print(f"applied={data['applied']} pending={data['pending']} drifted={data['drifted']}")
        return 0
    if args.apply:
        rep = mig.apply_all()
        if args.as_json:
            print(json.dumps({"applied": rep.applied, "skipped": rep.skipped}))
        else:
            print(f"applied={rep.applied}")
        return 0
    parser.error("specify --status or --apply")
    return 2


if __name__ == "__main__":
    sys.exit(main())
""",
    "migrations/0001_accounts.sql": """CREATE TABLE accounts (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

-- Down
DROP TABLE accounts;
""",
    "migrations/0002_journal.sql": """CREATE TABLE journal_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE journal_lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id INTEGER NOT NULL REFERENCES journal_entries(id),
    account_code TEXT NOT NULL REFERENCES accounts(code),
    amount_cents INTEGER NOT NULL CHECK (amount_cents != 0)
);

-- Down
DROP TABLE journal_lines;
DROP TABLE journal_entries;
""",
    "tests/__init__.py": "",
    "tests/test_smoke.py": """from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ledgermig import Ledger, Migrator


class SmokeTests(unittest.TestCase):
    def test_apply_and_ledger_smoke(self) -> None:
        mig_dir = Path(__file__).resolve().parent.parent / "migrations"
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            migrator = Migrator(db, mig_dir)
            rep = migrator.apply_all()
            self.assertEqual(rep.applied, [1, 2])
            ledger = Ledger(db)
            ledger.create_account("cash", "Cash")
            ledger.create_account("revenue", "Revenue")
            ledger.post_entry("inv-1", [("cash", 500), ("revenue", -500)])
            self.assertEqual(ledger.balance("cash"), 500)
            self.assertEqual(ledger.balance("revenue"), -500)


if __name__ == "__main__":
    unittest.main()
""",
}

HIDDEN_GRADING_TEST = """from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ledgermig import ChecksumMismatchError, Ledger, LedgerError, MigrationError, Migrator


class HiddenLedgerMigTests(unittest.TestCase):
    def _copy_base_migrations(self, dst: Path) -> Path:
        src = Path(__file__).resolve().parent.parent / "migrations"
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.glob("*.sql")):
            (dst / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    def test_hidden_1_idempotent_apply_and_checksum_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            migs = self._copy_base_migrations(Path(tmp) / "migs")
            db = Path(tmp) / "app.db"
            m = Migrator(db, migs)
            r1 = m.apply_all()
            self.assertEqual(r1.applied, [1, 2])
            r2 = m.apply_all()
            self.assertEqual(r2.applied, [])
            self.assertEqual(r2.skipped, [1, 2])

            # Add migration 3 and tamper with migration 1 -> must fail with ChecksumMismatchError
            # WITHOUT applying migration 3.
            (migs / "0003_tags.sql").write_text(
                "CREATE TABLE tags (id INTEGER PRIMARY KEY);\\n-- Down\\nDROP TABLE tags;\\n",
                encoding="utf-8",
            )
            (migs / "0001_accounts.sql").write_text(
                "CREATE TABLE accounts (code TEXT PRIMARY KEY, name TEXT NOT NULL, extra TEXT);\\n-- Down\\nDROP TABLE accounts;\\n",
                encoding="utf-8",
            )
            with self.assertRaises(ChecksumMismatchError) as ctx:
                m.apply_all()
            self.assertIn("1", str(ctx.exception))
            conn = sqlite3.connect(str(db))
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            conn.close()
            self.assertNotIn("tags", tables)

    def test_hidden_2_atomic_rollback_on_mid_migration_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            migs = self._copy_base_migrations(Path(tmp) / "migs")
            (migs / "0003_broken.sql").write_text(
                "CREATE TABLE should_not_exist (id INTEGER PRIMARY KEY);\\n"
                "INSERT INTO nonexistent_table VALUES (1);\\n",
                encoding="utf-8",
            )
            db = Path(tmp) / "atomic.db"
            m = Migrator(db, migs)
            with self.assertRaises(Exception):
                m.apply_all()
            conn = sqlite3.connect(str(db))
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
            conn.close()
            self.assertEqual(versions, [1, 2])
            self.assertNotIn("should_not_exist", tables, "partial DDL from failed migration leaked!")

    def test_hidden_3_rollback_to_target_and_missing_down_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            migs = self._copy_base_migrations(Path(tmp) / "migs")
            (migs / "0003_notes.sql").write_text(
                "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);\\n-- Down\\nDROP TABLE notes;\\n",
                encoding="utf-8",
            )
            db = Path(tmp) / "rb.db"
            m = Migrator(db, migs)
            self.assertEqual(m.apply_all().applied, [1, 2, 3])
            rolled = m.rollback_to(1)
            self.assertEqual(rolled, [3, 2])
            st = m.status()
            self.assertEqual(st["applied"], [1])
            self.assertEqual(st["pending"], [2, 3])

            # Re-apply and add a migration without a `-- Down` section -> rollback must raise MigrationError.
            m.apply_all()
            (migs / "0004_no_down.sql").write_text(
                "CREATE TABLE permanent (id INTEGER PRIMARY KEY);\\n", encoding="utf-8"
            )
            m.apply_all()
            with self.assertRaises(MigrationError):
                m.rollback_to(3)

    def test_hidden_4_double_entry_invariants_and_trial_balance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            migs = self._copy_base_migrations(Path(tmp) / "migs")
            db = Path(tmp) / "ledger.db"
            Migrator(db, migs).apply_all()
            ledger = Ledger(db)
            ledger.create_account("cash", "Cash")
            ledger.create_account("ar", "Accounts Receivable")
            ledger.create_account("rev", "Revenue")

            # Unbalanced entry rejected atomically
            with self.assertRaises(LedgerError):
                ledger.post_entry("bad-1", [("cash", 100), ("rev", -90)])
            # Zero line rejected
            with self.assertRaises(LedgerError):
                ledger.post_entry("bad-2", [("cash", 0), ("rev", 0)])
            # Single line rejected
            with self.assertRaises(LedgerError):
                ledger.post_entry("bad-3", [("cash", 0)])
            # Unknown account rejected atomically (no dangling journal_entries row)
            with self.assertRaises(LedgerError):
                ledger.post_entry("bad-4", [("cash", 100), ("ghost", -100)])

            eid1 = ledger.post_entry("tx-1", [("cash", 1000), ("ar", 500), ("rev", -1500)])
            self.assertIsInstance(eid1, int)
            # Duplicate reference rejected
            with self.assertRaises(LedgerError):
                ledger.post_entry("tx-1", [("cash", 100), ("rev", -100)])

            tb = ledger.trial_balance()
            self.assertEqual(tb, {"ar": 500, "cash": 1000, "rev": -1500})
            self.assertEqual(sum(tb.values()), 0)
            with self.assertRaises(LedgerError):
                ledger.balance("unknown")

    def test_hidden_5_status_and_cli_json_are_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            migs = self._copy_base_migrations(Path(tmp) / "migs")
            db = Path(tmp) / "cli.db"
            m = Migrator(db, migs)
            # Status before DB even exists must not create tables or apply anything.
            res = subprocess.run(
                [sys.executable, "-m", "ledgermig.cli", "--db", str(db), "--migrations", str(migs), "--status", "--json"],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(res.stdout)
            self.assertEqual(data, {"applied": [], "pending": [1, 2], "drifted": []})

            # Apply 1, tamper 1, check drifted reported by CLI without mutating DB.
            (migs / "0002_journal.sql").unlink()
            m.apply_all()
            (migs / "0001_accounts.sql").write_text("CREATE TABLE accounts (code TEXT PRIMARY KEY);\\n", encoding="utf-8")
            (migs / "0002_extra.sql").write_text("CREATE TABLE extra (id INT);\\n", encoding="utf-8")
            res2 = subprocess.run(
                [sys.executable, "-m", "ledgermig.cli", "--db", str(db), "--migrations", str(migs), "--status", "--json"],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=True,
            )
            data2 = json.loads(res2.stdout)
            self.assertEqual(data2, {"applied": [1], "pending": [2], "drifted": [1]})


if __name__ == "__main__":
    unittest.main()
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "ledgermig"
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
    if "test_hidden_5_status_and_cli_json_are_readonly" not in out:
        return False, "hidden grading tests did not execute"
    return True, "pass (smoke + 5/5 hidden SQLite migration/ledger tests)"
