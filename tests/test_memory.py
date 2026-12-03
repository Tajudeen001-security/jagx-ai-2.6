import pytest

from jagx.memory import MemoryStore


def test_memory_requires_explicit_consent(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    with pytest.raises(PermissionError):
        store.add(user_id="u1", content="My preferred language is Yoruba", consent=False)
    assert store.export(user_id="u1") == []


def test_memories_are_user_scoped_and_searchable(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    saved = store.add(user_id="u1", content="I prefer Yoruba explanations", consent=True)
    store.add(user_id="u2", content="I prefer French explanations", consent=True)
    assert [m.memory_id for m in store.search(user_id="u1", query="Yoruba language")] == [saved.memory_id]
    assert store.search(user_id="u2", query="Yoruba language") == []


def test_export_and_owner_scoped_delete(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    saved = store.add(user_id="u1", content="Remember my project name", consent=True)
    assert len(store.export(user_id="u1")) == 1
    assert store.delete(user_id="u2", memory_id=saved.memory_id) is False
    assert store.delete(user_id="u1", memory_id=saved.memory_id) is True
    assert store.export(user_id="u1") == []


def test_ttl_validation_and_expiry_pruning(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    with pytest.raises(ValueError):
        store.add(user_id="u1", content="x", consent=True, ttl_days=0)
    saved = store.add(user_id="u1", content="temporary note", consent=True, ttl_days=1)
    assert saved.expires_at is not None
    assert store.prune_expired() == 0


def test_limits_are_validated(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    with pytest.raises(ValueError):
        store.search(user_id="u1", query="something", limit=0)
    with pytest.raises(ValueError):
        store.add(user_id="u1", content="x" * 20001, consent=True)
