import re

from embeddings.embedder import CodeEmbedder
from vector_store.qdrant_store import QdrantStore, SearchPoint
from ingestion.indexer import sanitize_collection_name

_STOP_WORDS = {"the", "where", "are", "is", "how", "does", "do", "what", "when",
               "which", "for", "and", "or", "in", "to", "of", "a", "an", "with", "from"}


def _query_terms(query):
    return {term for term in re.findall(r"[a-zA-Z0-9_]+", query.lower())
            if len(term) >= 2 and term not in _STOP_WORDS}


def _lexical_score(query, payload):
    query_terms = _query_terms(query)
    if not query_terms:
        return 0.0
    content = str(payload.get("content", "")).lower()
    name = str(payload.get("name", "")).lower()
    path = str(payload.get("file_path", "")).lower()
    terms = set(re.findall(r"[a-zA-Z0-9_]+", content))
    matched = len(query_terms & terms)
    coverage = matched / len(query_terms)
    phrase_bonus = 2.0 if query.lower() in content else 0.0
    name_bonus = 3.0 if query.lower() == name else 1.0 if query.lower() in name else 0.0
    path_bonus = 1.0 if query.lower() in path else 0.0
    return coverage + phrase_bonus + name_bonus + path_bonus


def _rank_fusion(semantic, keyword, top_k, reciprocal_rank_constant=60):
    fused = {}
    points = {}
    for ranked in (semantic, keyword):
        for rank, point in enumerate(ranked, start=1):
            points[point.id] = point
            fused[point.id] = fused.get(point.id, 0.0) + 1.0 / (reciprocal_rank_constant + rank)
    result = [SearchPoint(point.id, point.payload or {}, fused[point.id])
              for point in points.values()]
    return sorted(result, key=lambda item: item.score, reverse=True)[:top_k]


class CodeRetriever:
    def __init__(self, collection_name="codebase", client=None, embedder=None):
        clean_name = sanitize_collection_name(collection_name)
        self.embedder = embedder
        self.vector_store = QdrantStore(collection_name=clean_name, client=client)

    def retrieve(self, query, top_k=5, mode="hybrid", filters=None):
        mode = mode.lower().replace(" ", "_")
        filters = {key: value for key, value in (filters or {}).items() if value}
        top_k = max(1, min(int(top_k), 100))

        if mode in ("exact", "exact_symbol", "symbol"):
            return self.vector_store.search_exact_symbol(query.strip(), top_k, filters)
        if mode == "keyword":
            if not _query_terms(query):
                return []
            results = self.vector_store.search_keyword(query, max(top_k * 5, top_k), filters)
            results.sort(key=lambda point: _lexical_score(query, point.payload or {}), reverse=True)
            return [SearchPoint(point.id, point.payload or {}, _lexical_score(query, point.payload or {}))
                    for point in results[:top_k]]
        if mode not in ("semantic", "hybrid"):
            raise ValueError("Search mode must be hybrid, semantic, keyword, or exact_symbol.")

        if self.embedder is None:
            self.embedder = CodeEmbedder()
        query_vector = self.embedder.embed([query])[0]
        semantic = self.vector_store.search(query_vector, max(top_k * 5, top_k), filters)
        if mode == "semantic":
            return semantic[:top_k]
        keyword = (self.vector_store.search_keyword(query, max(top_k * 5, top_k), filters)
                   if _query_terms(query) else [])
        keyword.sort(key=lambda point: _lexical_score(query, point.payload or {}), reverse=True)
        return _rank_fusion(semantic, keyword, top_k)
