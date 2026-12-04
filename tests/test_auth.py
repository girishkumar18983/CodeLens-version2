import auth


def test_account_identity_uses_provider_subject_and_upserts(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "accounts.sqlite3")
    first = auth.upsert_user("google", "google-sub-1", "old@example.com", "Old Name")
    updated = auth.upsert_user("google", "google-sub-1", "new@example.com", "New Name")
    other = auth.upsert_user("google", "google-sub-2", "new@example.com", "New Name")

    assert first["id"] == updated["id"]
    assert first["id"] != other["id"]
    assert updated["email"] == "new@example.com"
    assert updated["name"] == "Old Name"
    updated["name"] = "Preferred Name"
    auth.save_profile(updated)
    assert auth.upsert_user("google", "google-sub-1", "new@example.com", "New Name")["name"] == "Preferred Name"


def test_histories_are_isolated_by_user(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "accounts.sqlite3")
    first = auth.upsert_user("google", "one", "one@example.com", "One")
    second = auth.upsert_user("google", "two", "two@example.com", "Two")
    first_history = {"projects": [{"collection": "one"}], "qa": []}
    auth.save_history(first["id"], first_history)

    assert auth.load_history(first["id"]) == first_history
    assert auth.load_history(second["id"]) == {"projects": [], "qa": []}


def test_local_guest_account_and_history(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "accounts.sqlite3")
    guest = auth.local_user("guest-session-1", "guest@codelens.ai", "Guest", "Guest", "guest")
    auth.save_history(guest["id"], {"projects": [], "qa": [{"question": "hello"}]})

    assert guest["is_guest"] is True
    assert auth.load_history(guest["id"])["qa"][0]["question"] == "hello"


def test_vector_collection_names_are_namespaced_per_account():
    one = auth.collection_prefix("a" * 32)
    two = auth.collection_prefix("b" * 32)
    assert one != two
    assert (one + "repo").startswith(one)
    assert not (one + "repo").startswith(two)
