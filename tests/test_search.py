from types import SimpleNamespace

from retrieval.retriever import CodeRetriever, _lexical_score, _rank_fusion
from vector_store.qdrant_store import SearchPoint
from ingestion.chunker import CodeChunker, chunk_fingerprint


def point(point_id, content, name="", path=""):
    return SearchPoint(point_id, {"content": content, "name": name, "file_path": path})


def test_hybrid_rank_fusion_promotes_results_found_by_both_retrievers():
    semantic = [point("shared", "semantic hit"), point("semantic", "only semantic")]
    keyword = [point("shared", "keyword hit"), point("keyword", "only keyword")]

    results = _rank_fusion(semantic, keyword, top_k=3)

    assert results[0].id == "shared"
    assert results[0].score > results[1].score


def test_lexical_ranking_rewards_exact_symbol_and_phrase():
    exact = {"content": "def validate_token(value): return value", "name": "validate_token"}
    loose = {"content": "token validation happens in this helper", "name": "helper"}
    assert _lexical_score("validate_token", exact) > _lexical_score("validate_token", loose)


def test_exact_symbol_mode_does_not_load_embedding_model(monkeypatch):
    class Store:
        def search_exact_symbol(self, symbol, top_k, filters):
            return [point("1", "def handle(): pass", "handle")]

    retriever = CodeRetriever.__new__(CodeRetriever)
    retriever.embedder = None
    retriever.vector_store = Store()
    monkeypatch.setattr("retrieval.retriever.CodeEmbedder", lambda: (_ for _ in ()).throw(AssertionError("unexpected model load")))

    results = retriever.retrieve("handle", mode="exact_symbol", filters={"language": "python"})

    assert results[0].payload["name"] == "handle"
    assert retriever.embedder is None


def test_hybrid_mode_uses_filters_and_ranked_results():
    class Embedder:
        def embed(self, texts):
            vector = SimpleNamespace()
            vector.tolist = lambda: [0.1, 0.2]
            return [vector]

    class Store:
        def search(self, vector, limit, filters):
            assert filters["language"] == "python"
            return [point("semantic", "token validator")]

        def search_keyword(self, query, limit, filters):
            return [point("lexical", "validate token")]

    retriever = CodeRetriever.__new__(CodeRetriever)
    retriever.embedder = Embedder()
    retriever.vector_store = Store()
    results = retriever.retrieve("validate token", top_k=2, mode="hybrid", filters={"language": "python"})

    assert len(results) == 2
    assert results[0].score >= results[1].score


def test_chunk_metadata_exposes_search_facets_and_stable_fingerprint():
    chunk = CodeChunker().create_chunks([{
        "path": "src/auth/login.py",
        "language": "python",
        "code": [{"type": "function", "name": "login", "start_line": 2,
                  "end_line": 3, "content": "def login():\n    pass"}],
    }])[0]
    metadata = chunk["metadata"]
    assert metadata["file_ext"] == ".py"
    assert metadata["directories"] == ["src", "src/auth"]
    assert metadata["symbol"] == "login"
    first = chunk_fingerprint(chunk)
    assert chunk_fingerprint(chunk) == first
    chunk["content"] += "\n"
    assert chunk_fingerprint(chunk) != first
