"""Atomic account-level quota enforcement and usage metering."""
import math
import sqlite3
import uuid
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import auth
from subscription.plans import PLANS, normalize_plan
from ingestion.file_filter import get_language, should_ignore


class QuotaExceeded(RuntimeError):
    """Raised when a request would exceed the account's plan limits."""


class FeatureUnavailable(RuntimeError):
    """Raised when a feature is not included in the account's plan."""


def _connect():
    auth_db = auth._connect()
    auth_db.close()
    db_path = auth.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 15000")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS llm_usage (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, occurred_at TEXT NOT NULL,
            month TEXT NOT NULL, day TEXT NOT NULL, feature TEXT NOT NULL,
            provider TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL, tokens INTEGER NOT NULL,
            token_source TEXT NOT NULL, outcome TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS llm_usage_user_month ON llm_usage(user_id, month);
        CREATE INDEX IF NOT EXISTS llm_usage_user_day ON llm_usage(user_id, day);
        CREATE TABLE IF NOT EXISTS llm_reservations (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, month TEXT NOT NULL,
            day TEXT NOT NULL, reserved_tokens INTEGER NOT NULL, feature TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS llm_reservations_user_month ON llm_reservations(user_id, month);
        CREATE INDEX IF NOT EXISTS llm_reservations_user_day ON llm_reservations(user_id, day);
        CREATE TABLE IF NOT EXISTS repository_usage (
            user_id TEXT NOT NULL, collection TEXT NOT NULL, source_bytes INTEGER NOT NULL,
            updated_at TEXT NOT NULL, PRIMARY KEY(user_id, collection)
        );
        CREATE TABLE IF NOT EXISTS repository_reservations (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, collection TEXT NOT NULL,
            source_bytes INTEGER NOT NULL, created_at TEXT NOT NULL,
            UNIQUE(user_id, collection)
        );
    """)
    return connection


def account_plan(user_id):
    with _connect() as db:
        row = db.execute("SELECT plan FROM users WHERE id=?", (user_id,)).fetchone()
    return normalize_plan(row["plan"] if row else "free")


def plan_limits(user_id):
    key = account_plan(user_id)
    return {"key": key, **PLANS[key]}


def require_feature(user_id, feature):
    plan = plan_limits(user_id)
    if feature not in plan["features"]:
        raise FeatureUnavailable(
            f"{feature.replace('_', ' ').title()} is included with Pro and Team. Your account is on the Free plan."
        )
    return plan


def estimate_tokens(text):
    """Conservative character-based estimate used for admission before provider calls."""
    return max(1, math.ceil(len(text or "") / 3) + 64)


def reserve_llm_request(user_id, feature, input_estimate):
    now = datetime.now(timezone.utc)
    month, day = now.strftime("%Y-%m"), now.strftime("%Y-%m-%d")
    key = str(user_id or "api")
    reservation_id = uuid.uuid4().hex
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM llm_reservations WHERE created_at < ?",
                   ((now - timedelta(hours=1)).isoformat(),))
        row = db.execute("SELECT plan FROM users WHERE id=?", (key,)).fetchone()
        plan_key = normalize_plan(row["plan"] if row else "free")
        plan = PLANS[plan_key]
        if feature not in plan["features"]:
            raise FeatureUnavailable(
                f"{feature.replace('_', ' ').title()} is included with Pro and Team. Your account is on the Free plan."
            )
        daily_requests = db.execute("SELECT COUNT(*) FROM llm_usage WHERE user_id=? AND day=?", (key, day)).fetchone()[0]
        daily_reserved = db.execute("SELECT COUNT(*) FROM llm_reservations WHERE user_id=? AND day=?", (key, day)).fetchone()[0]
        if daily_requests + daily_reserved >= plan["daily_ai_requests"]:
            raise QuotaExceeded(f"Daily AI request limit reached ({plan['daily_ai_requests']}). Upgrade your plan or try again tomorrow.")
        used_tokens = db.execute("SELECT COALESCE(SUM(tokens), 0) FROM llm_usage WHERE user_id=? AND month=?", (key, month)).fetchone()[0]
        reserved_tokens = db.execute("SELECT COALESCE(SUM(reserved_tokens), 0) FROM llm_reservations WHERE user_id=? AND month=?", (key, month)).fetchone()[0]
        reserve_tokens = input_estimate + plan["max_output_tokens"]
        if used_tokens + reserved_tokens + reserve_tokens > plan["monthly_tokens"]:
            remaining = max(0, plan["monthly_tokens"] - used_tokens - reserved_tokens)
            raise QuotaExceeded(f"Monthly token quota reached. Approximately {remaining:,} tokens remain, below this request's reserved budget.")
        db.execute("INSERT INTO llm_reservations(id,user_id,month,day,reserved_tokens,feature,created_at) VALUES(?,?,?,?,?,?,?)",
                   (reservation_id, key, month, day, reserve_tokens, feature, now.isoformat()))
    return {"id": reservation_id, "user_id": key, "feature": feature, "max_output_tokens": plan["max_output_tokens"]}


def finalize_llm_request(reservation, *, input_tokens=0, output_tokens=0,
                         provider="unknown", model="unknown", token_source="estimated", outcome="success"):
    if not reservation:
        return
    now = datetime.now(timezone.utc)
    input_tokens, output_tokens = max(0, int(input_tokens)), max(0, int(output_tokens))
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT month, day FROM llm_reservations WHERE id=?", (reservation["id"],)).fetchone()
        if row is None:
            return
        db.execute("INSERT INTO llm_usage(id,user_id,occurred_at,month,day,feature,provider,model,input_tokens,output_tokens,tokens,token_source,outcome) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (uuid.uuid4().hex, reservation["user_id"], now.isoformat(), row["month"], row["day"],
                    reservation["feature"], provider, model, input_tokens, output_tokens,
                    input_tokens + output_tokens, token_source, outcome))
        db.execute("DELETE FROM llm_reservations WHERE id=?", (reservation["id"],))


def reserve_repository(user_id, collection, source_bytes):
    """Reserve a repository slot and source-byte budget before embedding/upserting."""
    key, collection = str(user_id or "api"), str(collection)
    source_bytes = max(0, int(source_bytes))
    reservation_id = uuid.uuid4().hex
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM repository_reservations WHERE created_at < ?",
                   ((datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),))
        row = db.execute("SELECT plan FROM users WHERE id=?", (key,)).fetchone()
        plan = PLANS[normalize_plan(row["plan"] if row else "free")]
        if source_bytes > plan["max_repository_bytes"]:
            raise QuotaExceeded(f"Repository is {source_bytes / (1024 * 1024):.1f} MiB; the {plan['name']} per-repository limit is {plan['max_repository_bytes'] / (1024 * 1024):.0f} MiB.")
        existing = db.execute("SELECT source_bytes FROM repository_usage WHERE user_id=? AND collection=?", (key, collection)).fetchone()
        if db.execute("SELECT 1 FROM repository_reservations WHERE user_id=? AND collection=?", (key, collection)).fetchone():
            raise QuotaExceeded("Indexing is already in progress for this repository.")
        repo_count = db.execute("SELECT COUNT(*) FROM repository_usage WHERE user_id=?", (key,)).fetchone()[0]
        pending_new = db.execute("SELECT COUNT(*) FROM repository_reservations r WHERE user_id=? AND NOT EXISTS (SELECT 1 FROM repository_usage u WHERE u.user_id=r.user_id AND u.collection=r.collection)", (key,)).fetchone()[0]
        if not existing and repo_count + pending_new >= plan["max_repositories"]:
            raise QuotaExceeded(f"Repository limit reached ({plan['max_repositories']} on {plan['name']}). Upgrade or remove an indexed repository.")
        committed_bytes = db.execute("SELECT COALESCE(SUM(source_bytes),0) FROM repository_usage WHERE user_id=? AND collection<>?", (key, collection)).fetchone()[0]
        pending_bytes = db.execute("SELECT COALESCE(SUM(source_bytes),0) FROM repository_reservations WHERE user_id=?", (key,)).fetchone()[0]
        if committed_bytes + pending_bytes + source_bytes > plan["storage_bytes"]:
            remaining = max(0, plan["storage_bytes"] - committed_bytes - pending_bytes)
            raise QuotaExceeded(f"Indexed source storage limit reached. {remaining / (1024 * 1024):.1f} MiB remain on the {plan['name']} plan.")
        db.execute("INSERT INTO repository_reservations(id,user_id,collection,source_bytes,created_at) VALUES(?,?,?,?,?)",
                   (reservation_id, key, collection, source_bytes, datetime.now(timezone.utc).isoformat()))
    return {"id": reservation_id, "user_id": key, "collection": collection}


def commit_repository(reservation):
    if not reservation:
        return
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT source_bytes FROM repository_reservations WHERE id=?", (reservation["id"],)).fetchone()
        if row is None:
            return
        db.execute("INSERT INTO repository_usage(user_id,collection,source_bytes,updated_at) VALUES(?,?,?,?) ON CONFLICT(user_id,collection) DO UPDATE SET source_bytes=excluded.source_bytes,updated_at=excluded.updated_at",
                   (reservation["user_id"], reservation["collection"], row["source_bytes"], datetime.now(timezone.utc).isoformat()))
        db.execute("DELETE FROM repository_reservations WHERE id=?", (reservation["id"],))


def release_repository(reservation):
    if reservation:
        with _connect() as db:
            db.execute("DELETE FROM repository_reservations WHERE id=?", (reservation["id"],))


def sync_repository_usage(user_id, collection, source_bytes):
    """Register previously indexed history records once for quota accounting."""
    with _connect() as db:
        db.execute("INSERT OR IGNORE INTO repository_usage(user_id,collection,source_bytes,updated_at) VALUES(?,?,?,?)",
                   (str(user_id), str(collection), max(0, int(source_bytes)), datetime.now(timezone.utc).isoformat()))


def measure_repository_source_bytes(repository_root):
    """Measure supported source files counted against the indexed-source quota."""
    root = Path(repository_root)
    if not root.is_dir():
        return 0
    total = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and name not in {
            ".git", "node_modules", "vendor", "dist", "build", ".venv", "venv", "target",
            "__pycache__", ".pytest_cache",
        })
        for name in names:
            path = Path(base) / name
            try:
                if get_language(path) and not should_ignore(path.relative_to(root)):
                    total += path.stat().st_size
            except OSError:
                continue
    return total


def usage_summary(user_id):
    now = datetime.now(timezone.utc)
    month, day = now.strftime("%Y-%m"), now.strftime("%Y-%m-%d")
    key = str(user_id or "api")
    with _connect() as db:
        row = db.execute("SELECT plan FROM users WHERE id=?", (key,)).fetchone()
        plan_key = normalize_plan(row["plan"] if row else "free")
        usage = db.execute("SELECT COUNT(*) AS requests, COALESCE(SUM(tokens),0) AS tokens, COALESCE(SUM(input_tokens),0) AS input_tokens, COALESCE(SUM(output_tokens),0) AS output_tokens FROM llm_usage WHERE user_id=? AND month=? AND outcome='success'", (key, month)).fetchone()
        today = db.execute("SELECT COUNT(*) FROM llm_usage WHERE user_id=? AND day=?", (key, day)).fetchone()[0]
        repositories = db.execute("SELECT collection,source_bytes,updated_at FROM repository_usage WHERE user_id=? ORDER BY collection", (key,)).fetchall()
        features = db.execute("SELECT feature,COUNT(*) AS requests,SUM(tokens) AS tokens FROM llm_usage WHERE user_id=? AND month=? GROUP BY feature ORDER BY feature", (key, month)).fetchall()
        token_sources = db.execute("SELECT token_source,COUNT(*) AS requests,SUM(tokens) AS tokens FROM llm_usage WHERE user_id=? AND month=? AND outcome='success' GROUP BY token_source ORDER BY token_source", (key, month)).fetchall()
    return {
        "plan": {"key": plan_key, **PLANS[plan_key]},
        "month": month, "tokens": usage["tokens"], "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"], "monthly_requests": usage["requests"],
        "daily_requests": today, "repositories": len(repositories),
        "storage_bytes": sum(item["source_bytes"] for item in repositories),
        "repository_usage": [dict(item) for item in repositories],
        "feature_usage": [dict(item) for item in features],
        "token_sources": [dict(item) for item in token_sources],
    }


def set_account_plan(user_id, plan):
    """Billing adapter hook; call only after a verified billing event/admin action."""
    from subscription.plans import normalize_plan
    normalized = normalize_plan(plan)
    with _connect() as db:
        updated = db.execute("UPDATE users SET plan=? WHERE id=?", (normalized, str(user_id))).rowcount
    if not updated:
        raise ValueError("Account does not exist.")
    return normalized
