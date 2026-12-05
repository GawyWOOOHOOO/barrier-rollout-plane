"""Durable, bounded rollout admission with exact-policy acceptance.

SQLite is the coordinator's local durable journal, not a distributed database.
Workers must never share a connection. All transitions use BEGIN IMMEDIATE and
fenced random lease tokens; a completed payload is durable before confirmation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any


class ContractError(ValueError):
    """An immutable identity, payload, or state contract was violated."""


class QueueFull(ContractError):
    pass


class StaleLease(ContractError):
    pass


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sample_id_for(run_id: str, policy_id: str, sample_key: str) -> str:
    return hashlib.sha256(canonical([run_id, policy_id, sample_key]).encode()).hexdigest()


@dataclass(frozen=True)
class Lease:
    sample_id: str
    run_id: str
    policy_id: str
    token: str
    attempt: int
    request: dict
    expires_at: float


class Store:
    def __init__(self, path: str | Path, capacity: int = 64, lease_seconds: float = 30):
        if capacity < 1 or not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("positive capacity and finite positive lease required")
        self.capacity, self.lease_seconds = capacity, lease_seconds
        self.db = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            self.db.close()
            raise ContractError("WAL required; use a local filesystem")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS config (singleton INTEGER PRIMARY KEY CHECK(singleton=1), capacity INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, manifest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS policies (run_id TEXT NOT NULL, policy_id TEXT NOT NULL, metadata TEXT NOT NULL,
          PRIMARY KEY(run_id,policy_id));
        CREATE TABLE IF NOT EXISTS samples (
          seq INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT UNIQUE NOT NULL,
          run_id TEXT NOT NULL, policy_id TEXT NOT NULL, sample_key TEXT NOT NULL,
          request TEXT NOT NULL, priority REAL NOT NULL, state TEXT NOT NULL,
          worker_id TEXT, lease_token TEXT, expires_at REAL, attempt INTEGER NOT NULL DEFAULT 0,
          payload TEXT);
        CREATE TABLE IF NOT EXISTS events (
          seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, kind TEXT NOT NULL,
          sample_id TEXT, detail TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS pending ON samples(run_id,policy_id,state,priority,seq);
        """)
        try:
            with self._transaction():
                self.db.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (capacity,))
                if self.db.execute("SELECT capacity FROM config").fetchone()[0] != capacity:
                    raise ContractError("capacity differs from durable store configuration")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _event(self, kind, sample_id=None, at=None, **detail):
        self.db.execute("INSERT INTO events(at,kind,sample_id,detail) VALUES (?,?,?,?)",
                        (time.time() if at is None else at, kind, sample_id, canonical(detail)))

    def register_run(self, run_id: str, manifest: dict):
        if not run_id:
            raise ContractError("run_id must be nonempty")
        value = canonical(manifest)
        with self._transaction():
            row = self.db.execute("SELECT manifest FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row and row[0] != value:
                raise ContractError("run manifest is immutable")
            if not row:
                self.db.execute("INSERT INTO runs VALUES (?,?)", (run_id, value))
                self._event("run_registered", run_id=run_id)

    def register_policy(self, run_id: str, policy_id: str, metadata: dict):
        if not policy_id:
            raise ContractError("policy_id must be nonempty")
        value = canonical(metadata)
        with self._transaction():
            if not self.db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
                raise ContractError("unknown run")
            row = self.db.execute("SELECT metadata FROM policies WHERE run_id=? AND policy_id=?", (run_id, policy_id)).fetchone()
            if row and row[0] != value:
                raise ContractError("policy metadata is immutable")
            if not row:
                self.db.execute("INSERT INTO policies VALUES (?,?,?)", (run_id, policy_id, value))
                self._event("policy_registered", run_id=run_id, policy_id=policy_id)

    def enqueue(self, run_id: str, policy_id: str, sample_key: str, request: dict, priority: float = 0) -> str:
        if not math.isfinite(priority):
            raise ContractError("finite priority required")
        sid, request_json = sample_id_for(run_id, policy_id, sample_key), canonical(request)
        with self._transaction():
            if not self.db.execute("SELECT 1 FROM policies WHERE run_id=? AND policy_id=?", (run_id, policy_id)).fetchone():
                raise ContractError("unknown run/policy")
            row = self.db.execute("SELECT request,priority FROM samples WHERE sample_id=?", (sid,)).fetchone()
            if row:
                if row[0] != request_json or row[1] != priority:
                    raise ContractError("sample request and priority are immutable")
                return sid
            if self.db.execute("SELECT COUNT(*) FROM samples WHERE state!='accepted'").fetchone()[0] >= self.capacity:
                raise QueueFull("bounded outstanding queue is full")
            self.db.execute("INSERT INTO samples(sample_id,run_id,policy_id,sample_key,request,priority,state) VALUES (?,?,?,?,?,?,'queued')",
                            (sid, run_id, policy_id, sample_key, request_json, priority))
            self._event("enqueued", sid, run_id=run_id, policy_id=policy_id)
        return sid

    def claim(self, worker_id: str, run_id: str, policy_id: str, now: float | None = None) -> Lease | None:
        now = time.time() if now is None else now
        if not worker_id or not math.isfinite(now):
            raise ContractError("worker identity and finite time required")
        with self._transaction():
            expired = self.db.execute("SELECT sample_id,attempt FROM samples WHERE run_id=? AND policy_id=? AND state='leased' AND expires_at<=?", (run_id, policy_id, now)).fetchall()
            for row in expired:
                self.db.execute("UPDATE samples SET state='queued' WHERE sample_id=?", (row[0],))
                self._event("lease_expired", row[0], now, attempt=row[1])
            row = self.db.execute("SELECT * FROM samples WHERE run_id=? AND policy_id=? AND state='queued' ORDER BY priority,seq LIMIT 1", (run_id, policy_id)).fetchone()
            if row is None:
                return None
            token, attempt, expiry = secrets.token_hex(16), row["attempt"] + 1, now + self.lease_seconds
            self.db.execute("UPDATE samples SET state='leased',worker_id=?,lease_token=?,expires_at=?,attempt=? WHERE sample_id=?", (worker_id, token, expiry, attempt, row["sample_id"]))
            self._event("leased", row["sample_id"], now, worker_id=worker_id, attempt=attempt, expires_at=expiry)
            return Lease(row["sample_id"], run_id, policy_id, token, attempt, json.loads(row["request"]), expiry)

    @staticmethod
    def _payload(payload):
        if not isinstance(payload, dict):
            raise ContractError("payload must be a mapping")
        ids, probs = payload.get("token_ids"), payload.get("behavior_logprobs")
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ContractError("nonempty nonnegative integer token_ids required")
        if not isinstance(probs, list) or len(ids) != len(probs) or any(type(x) not in (int, float) or not math.isfinite(x) or x > 1e-6 for x in probs):
            raise ContractError("one finite nonpositive behavior logprob per token required")
        return canonical(payload)

    def complete(self, lease: Lease, payload: dict, now: float | None = None) -> bool:
        """Durably stage generated evidence; False means exact idempotent replay."""
        value, now = self._payload(payload), time.time() if now is None else now
        if not math.isfinite(now):
            raise ContractError("finite time required")
        with self._transaction():
            row = self.db.execute("SELECT * FROM samples WHERE sample_id=?", (lease.sample_id,)).fetchone()
            if row is None or row["run_id"] != lease.run_id or row["policy_id"] != lease.policy_id:
                raise StaleLease("unknown sample or incorrect run/policy")
            if row["lease_token"] != lease.token or row["attempt"] != lease.attempt:
                raise StaleLease("fenced lease")
            if row["state"] in ("completed", "accepted"):
                if row["payload"] != value:
                    raise ContractError("completed evidence is immutable")
                return False
            if row["state"] != "leased" or row["expires_at"] <= now:
                raise StaleLease("expired or inactive lease")
            self.db.execute("UPDATE samples SET state='completed',payload=? WHERE sample_id=?", (value, lease.sample_id))
            self._event("completed", lease.sample_id, now, attempt=lease.attempt, payload_sha256=hashlib.sha256(value.encode()).hexdigest())
        return True

    def accept(self, sample_id: str, run_id: str, policy_id: str) -> bool:
        """Accept only evidence for the learner's explicit current policy."""
        with self._transaction():
            row = self.db.execute("SELECT * FROM samples WHERE sample_id=?", (sample_id,)).fetchone()
            if row is None or row["run_id"] != run_id or row["policy_id"] != policy_id:
                raise ContractError("acceptance requires exact run/policy identity")
            if row["state"] == "accepted":
                return False
            if row["state"] != "completed":
                raise ContractError("only durable completed samples can be accepted")
            self.db.execute("UPDATE samples SET state='accepted' WHERE sample_id=?", (sample_id,))
            self._event("accepted", sample_id, run_id=run_id, policy_id=policy_id, version_lag=0)
        return True

    def get(self, sample_id: str) -> dict:
        row = self.db.execute("SELECT * FROM samples WHERE sample_id=?", (sample_id,)).fetchone()
        if row is None:
            raise KeyError(sample_id)
        result = dict(row)
        result["request"] = json.loads(result["request"])
        result["payload"] = json.loads(result["payload"]) if result["payload"] is not None else None
        return result

    def events(self) -> list[dict]:
        result = [dict(r) for r in self.db.execute("SELECT * FROM events ORDER BY seq")]
        for row in result:
            row["detail"] = json.loads(row["detail"])
        return result
