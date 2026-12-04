import copy

from ingestion.indexer import RepositoryIndexer


class Vector:
    def tolist(self):
        return [0.1, 0.2]


class FakeStore:
    def __init__(self):
        self.collection = False
        self.points = {}
        self.upserts = 0

    def list_collections(self):
        return ["test_collection"] if self.collection else []

    def get_existing_hashes(self, chunks):
        return {chunk_id: value["source_hash"] for chunk_id, value in self.points.items()}

    def create_collection(self, vector_size, recreate=False):
        self.collection = True
        if recreate:
            self.points.clear()

    def add_chunks(self, chunks, embeddings):
        self.upserts += len(chunks)
        for chunk in chunks:
            self.points[chunk["chunk_id"]] = {"source_hash": chunk["source_hash"]}

    def ensure_search_indexes(self):
        pass

    def delete_stale_chunks(self, repository_id, expected_chunk_ids):
        expected = set(expected_chunk_ids)
        stale = set(self.points) - expected
        for chunk_id in stale:
            del self.points[chunk_id]
        return len(stale)


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [Vector() for _ in texts]


def test_reindex_skips_unchanged_embeddings_and_upserts_stable_chunk_ids():
    chunk = {
        "chunk_id": "src/a.py::function::0",
        "content": "def a(): return 1",
        "metadata": {"file_path": "src/a.py", "name": "a", "type": "function"},
    }
    indexer = RepositoryIndexer.__new__(RepositoryIndexer)
    indexer.collection_name = "test_collection"
    indexer.pipeline = type("Pipeline", (), {
        "ingest": lambda self, _: {
            "repository_path": "/tmp/repo",
            "files": ["src/a.py"],
            "chunks": [copy.deepcopy(chunk)],
        }
    })()
    indexer.embedder = FakeEmbedder()
    indexer.store = FakeStore()

    first = indexer.index_repository("/tmp/repo")
    second = indexer.index_repository("/tmp/repo")

    assert first["updated_chunks"] == 1
    assert second["updated_chunks"] == 0
    assert indexer.embedder.calls == 1
    assert indexer.store.upserts == 1
    assert len(indexer.store.points) == 1
