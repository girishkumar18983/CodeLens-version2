"""Small persistent account and history store for the Streamlit application."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path


DB_PATH = Path(os.getenv("CODELENS_AUTH_DB", Path(__file__).resolve().parent / "data" / "accounts.sqlite3"))


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, provider TEXT NOT NULL, provider_subject TEXT NOT NULL,
            email TEXT NOT NULL, name TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'Software Engineer',
            plan TEXT NOT NULL DEFAULT 'free',
            UNIQUE(provider, provider_subject)
        );
        CREATE TABLE IF NOT EXISTS histories (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            data TEXT NOT NULL
        );
    """)
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(users)")}
    if "plan" not in columns:
        connection.execute("ALTER TABLE users ADD COLUMN plan TEXT NOT NULL DEFAULT 'free'")
    connection.commit()
    return connection


def account_id(provider, subject):
    """Return an opaque stable ID; never use email as an identity key."""
    return hashlib.sha256(f"{provider}\0{subject}".encode()).hexdigest()[:32]


def collection_prefix(user_id):
    return "u_" + user_id[:16] + "_"


def upsert_user(provider, subject, email, name):
    uid = account_id(provider, subject)
    with _connect() as db:
        db.execute("""INSERT INTO users(id, provider, provider_subject, email, name)
            VALUES (?, ?, ?, ?, ?) ON CONFLICT(provider, provider_subject) DO UPDATE SET
            email=excluded.email""", (uid, provider, subject, email, name))
        row = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return {"id": row["id"], "email": row["email"], "name": row["name"],
            "role": row["role"], "user_type": "member", "is_guest": False,
            "provider": row["provider"], "plan": row["plan"]}


def local_user(user_id, email, name, role, kind):
    with _connect() as db:
        db.execute("""INSERT INTO users(id, provider, provider_subject, email, name, role)
            VALUES (?, 'local', ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET
            email=excluded.email, name=excluded.name, role=excluded.role""",
                   (user_id, user_id, email, name, role))
    return {"id": user_id, "email": email, "name": name, "role": role,
            "user_type": kind, "is_guest": kind == "guest", "plan": "free"}


def save_profile(user):
    if user.get("is_guest"):
        return
    with _connect() as db:
        db.execute("UPDATE users SET name=?, role=? WHERE id=?",
                   (user["name"], user.get("role", "Software Engineer"), user["id"]))


def load_history(user_id):
    with _connect() as db:
        row = db.execute("SELECT data FROM histories WHERE user_id=?", (user_id,)).fetchone()
    return json.loads(row["data"]) if row else {"projects": [], "qa": []}


def save_history(user_id, history):
    with _connect() as db:
        db.execute("""INSERT INTO histories(user_id, data) VALUES (?, ?)
            ON CONFLICT(user_id) DO UPDATE SET data=excluded.data""",
                   (user_id, json.dumps(history)))
