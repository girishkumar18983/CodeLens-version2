import os
import hashlib
import re
from dataclasses import dataclass
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.models import (Distance,VectorParams,PointStruct)

load_dotenv(override=True)

_SHARED_LOCAL_CLIENT = None
_INDEXED_COLLECTIONS = set()
_SEARCH_STOP_WORDS = {"the", "where", "are", "is", "how", "does", "do", "what", "when",
                      "which", "for", "and", "or", "in", "to", "of", "a", "an", "with", "from"}


def _keyword_terms(query):
    return [term for term in dict.fromkeys(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
            if len(term) >= 2 and term not in _SEARCH_STOP_WORDS]


@dataclass
class SearchPoint:
    id: int | str
    payload: dict
    score: float = 0.0


def _point_id(chunk_id):
    return int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest()[:16], 16)

def get_shared_local_client(storage_path="data/qdrant_db"):
    global _SHARED_LOCAL_CLIENT
    if _SHARED_LOCAL_CLIENT is None:
        os.makedirs(storage_path, exist_ok=True)
        try:
            _SHARED_LOCAL_CLIENT = QdrantClient(path=storage_path)
        except RuntimeError as e:
            print(f"Notice: Storage folder '{storage_path}' is locked by another instance ({e}). Falling back to in-memory Qdrant storage.")
            _SHARED_LOCAL_CLIENT = QdrantClient(":memory:")
    return _SHARED_LOCAL_CLIENT

class QdrantStore:
    def __init__(self, collection_name="codebase", client=None):
        load_dotenv(override=True)
        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip()

        # Check if local embedded storage or placeholder
        is_placeholder = "your-cluster-url" in qdrant_url or "your-qdrant-api-key" in qdrant_api_key
        self._is_local = qdrant_url.lower() in ("local", ":memory:", "") or is_placeholder

        if client is not None:
            self.client = client
        elif self._is_local:
            self._init_local_client()
        else:
            kwargs = {"url": qdrant_url}
            if qdrant_api_key and not is_placeholder:
                kwargs["api_key"] = qdrant_api_key
            try:
                self.client = QdrantClient(**kwargs)
            except Exception:
                self._switch_to_local()

        self.collection_name = collection_name

    def _ensure_payload_indexes(self):
        key = (id(self.client), self.collection_name)
        if key in _INDEXED_COLLECTIONS:
            return
        indexes = {
            "file_path": models.PayloadSchemaType.KEYWORD,
            "file_ext": models.PayloadSchemaType.KEYWORD,
            "directory": models.PayloadSchemaType.KEYWORD,
            "directories": models.PayloadSchemaType.KEYWORD,
            "language": models.PayloadSchemaType.KEYWORD,
            "type": models.PayloadSchemaType.KEYWORD,
            "name": models.PayloadSchemaType.KEYWORD,
            "symbol": models.PayloadSchemaType.KEYWORD,
            "repository_id": models.PayloadSchemaType.KEYWORD,
            "content": models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                min_token_len=2,
                max_token_len=32,
                lowercase=True,
            ),
        }
        for field_name, schema in indexes.items():
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception:
                # Existing indexes are expected; unsupported indexes should not
                # prevent semantic search on an older Qdrant deployment.
                continue
        _INDEXED_COLLECTIONS.add(key)

    def ensure_search_indexes(self):
        self._ensure_payload_indexes()

    def _init_local_client(self):
        self.client = get_shared_local_client("data/qdrant_db")
        self._is_local = True

    def _switch_to_local(self):
        print("Falling back to local embedded Qdrant storage at 'data/qdrant_db'")
        self._init_local_client()

    def list_collections(self):
        try:
            collections = self.client.get_collections()
            return [c.name for c in collections.collections]
        except Exception as e:
            if not self._is_local:
                self._switch_to_local()
                return self.list_collections()
            return []

    def create_collection(self, vector_size: int, recreate: bool = False):
        try:
            existing_collections = self.list_collections()
        except Exception:
            if not self._is_local:
                self._switch_to_local()
                existing_collections = self.list_collections()
            else:
                existing_collections = []

        if recreate and self.collection_name in existing_collections:
            self.client.delete_collection(collection_name=self.collection_name)
            print(f"Deleted existing collection for recreation: {self.collection_name}")
            existing_collections.remove(self.collection_name)
            _INDEXED_COLLECTIONS.discard((id(self.client), self.collection_name))

        if self.collection_name not in existing_collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                )
            )
            print(f"Created collection: {self.collection_name}")
        else:
            print(f"Collection already exists: {self.collection_name}")
        self._ensure_payload_indexes()

    def add_chunks(self, chunks, embeddings, batch_size=100):
        total_chunks = len(chunks)
        if total_chunks == 0:
            return

        for start in range(0, total_chunks, batch_size):
            end = min(start + batch_size, total_chunks)
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]

            points = []

            for chunk, embedding in zip(batch_chunks, batch_embeddings):
                point_id = _point_id(chunk["chunk_id"])

                point = PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "content": chunk["content"],
                        "source_hash": chunk.get("source_hash"),
                        **chunk["metadata"]
                    }
                )

                points.append(point)

            self.client.upsert(collection_name=self.collection_name, points=points)
            print(f"Uploaded chunks {start + 1}-{end} of {total_chunks}")

        print(f"Successfully uploaded {total_chunks} chunks")

    @staticmethod
    def _filter(filters=None, *, keyword_text=None, exact_symbol=None):
        must = []
        should = []
        filters = filters or {}
        if keyword_text:
            terms = _keyword_terms(keyword_text)[:8]
            should = [models.FieldCondition(key="content", match=models.MatchText(text=term))
                      for term in terms]
        if exact_symbol:
            must.extend([
                models.FieldCondition(key="name", match=models.MatchValue(value=exact_symbol)),
                models.FieldCondition(key="type", match=models.MatchAny(any=["function", "class"])),
            ])
        for key in ("language", "file_path"):
            value = filters.get(key)
            if value:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        symbol = filters.get("symbol")
        if symbol and not exact_symbol:
            must.append(models.FieldCondition(key="name", match=models.MatchValue(value=symbol)))
        file_type = filters.get("file_type")
        if file_type:
            file_type = file_type.lower()
            must.append(models.FieldCondition(key="file_ext", match=models.MatchValue(
                value=file_type if file_type.startswith(".") else "." + file_type)))
        directory = str(filters.get("directory") or "").strip("/\\")
        if directory:
            must.append(models.FieldCondition(key="directories", match=models.MatchValue(value=directory)))
        return models.Filter(must=must or None, should=should or None) if must or should else None

    @staticmethod
    def _matches_filters(payload, filters=None):
        filters = filters or {}
        path = str(payload.get("file_path", ""))
        extension = str(payload.get("file_ext") or os.path.splitext(path)[1]).lower()
        if filters.get("file_type"):
            wanted = filters["file_type"].lower()
            wanted = wanted if wanted.startswith(".") else "." + wanted
            if extension != wanted:
                return False
        if filters.get("directory"):
            wanted_dir = str(filters["directory"]).strip("/\\")
            dirs = payload.get("directories") or []
            if wanted_dir not in dirs and not (path == wanted_dir or path.startswith(wanted_dir + "/")):
                return False
        if filters.get("language") and payload.get("language") != filters["language"]:
            return False
        if filters.get("file_path") and path != filters["file_path"]:
            return False
        if filters.get("symbol") and payload.get("name") != filters["symbol"]:
            return False
        return True

    def search(self, query_vector, limit=5, filters=None):
        try:
            self._ensure_payload_indexes()
            query_filter = self._filter(filters)
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector.tolist(),
                limit=max(limit * 10, 100),
                query_filter=query_filter,
                with_payload=True,
            )
            points = list(results.points)
            if filters and len(points) < limit:
                # New payload indexes may not exist on collections created by older
                # CodeLens versions. Retry broadly, then apply the filters locally.
                broader = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector.tolist(),
                    limit=max(limit * 10, 100),
                    query_filter=self._filter({"language": filters.get("language"),
                                               "file_path": filters.get("file_path"),
                                               "symbol": filters.get("symbol")}),
                    with_payload=True,
                )
                points.extend(broader.points)
            unique = {point.id: point for point in points}
            points = [point for point in unique.values()
                      if self._matches_filters(point.payload or {}, filters)]
            return points[:limit]
        except Exception as e:
            print(f"Error querying collection '{self.collection_name}': {e}")
            return []

    def search_keyword(self, query, limit=10, filters=None):
        if not _keyword_terms(query):
            return []
        try:
            self._ensure_payload_indexes()
            result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._filter(filters, keyword_text=query),
                limit=max(100, limit * 10),
                with_payload=True,
                with_vectors=False,
            )
            if filters and len(result) < limit and (filters.get("file_type") or filters.get("directory")):
                broader, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=self._filter({"language": filters.get("language"),
                                                "file_path": filters.get("file_path"),
                                                "symbol": filters.get("symbol")}, keyword_text=query),
                    limit=max(100, limit * 10),
                    with_payload=True,
                    with_vectors=False,
                )
                ids = {point.id for point in result}
                result.extend(point for point in broader if point.id not in ids)
            points = [point for point in result if self._matches_filters(point.payload or {}, filters)]
            return points
        except Exception as e:
            print(f"Error running keyword search in '{self.collection_name}': {e}")
            # Older Qdrant servers may not support text indexes. Keep keyword
            # search functional with a bounded payload scan in that case.
            try:
                terms = set(_keyword_terms(query))
                offset = None
                candidates = []
                while len(candidates) < 5000:
                    batch, offset = self.client.scroll(
                        collection_name=self.collection_name,
                        scroll_filter=self._filter({"language": (filters or {}).get("language"),
                                                    "file_path": (filters or {}).get("file_path"),
                                                    "symbol": (filters or {}).get("symbol")}),
                        limit=min(256, 5000 - len(candidates)), offset=offset,
                        with_payload=True, with_vectors=False,
                    )
                    for point in batch:
                        payload = point.payload or {}
                        if not self._matches_filters(payload, filters):
                            continue
                        text = " ".join(str(payload.get(key, "")) for key in ("content", "name", "file_path")).lower()
                        matched = sum(term in text for term in terms)
                        if matched:
                            candidates.append(SearchPoint(point.id, payload, matched / max(len(terms), 1)))
                    if offset is None:
                        break
                candidates.sort(key=lambda point: point.score, reverse=True)
                return candidates[:limit]
            except Exception:
                return []

    def search_exact_symbol(self, symbol, limit=10, filters=None):
        try:
            self._ensure_payload_indexes()
            result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._filter(filters, exact_symbol=symbol),
                limit=max(100, limit * 10),
                with_payload=True,
                with_vectors=False,
            )
            if filters and len(result) < limit and (filters.get("file_type") or filters.get("directory")):
                broader, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=self._filter({"language": filters.get("language"),
                                                "file_path": filters.get("file_path")}, exact_symbol=symbol),
                    limit=max(100, limit * 10),
                    with_payload=True,
                    with_vectors=False,
                )
                ids = {point.id for point in result}
                result.extend(point for point in broader if point.id not in ids)
            points = [point for point in result if self._matches_filters(point.payload or {}, filters)]
            points.sort(key=lambda point: (
                str((point.payload or {}).get("file_path", "")),
                int((point.payload or {}).get("start_line", 0) or 0),
            ))
            return [SearchPoint(point.id, point.payload or {}, 1.0) for point in points[:limit]]
        except Exception as e:
            print(f"Error looking up symbol '{symbol}' in '{self.collection_name}': {e}")
            return []

    def get_existing_hashes(self, chunks, batch_size=256):
        hashes = {}
        if self.collection_name not in self.list_collections():
            return hashes
        ids = [_point_id(chunk["chunk_id"]) for chunk in chunks]
        for start in range(0, len(ids), batch_size):
            try:
                points = self.client.retrieve(
                    collection_name=self.collection_name,
                    ids=ids[start:start + batch_size],
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception:
                continue
            for point in points:
                payload = point.payload or {}
                if payload.get("chunk_id"):
                    hashes[payload["chunk_id"]] = payload.get("source_hash")
        return hashes

    def delete_stale_chunks(self, repository_id, expected_chunk_ids):
        if self.collection_name not in self.list_collections():
            return 0
        expected = {_point_id(chunk_id) for chunk_id in expected_chunk_ids}
        offset = None
        stale = []
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(must=[models.FieldCondition(
                    key="repository_id", match=models.MatchValue(value=repository_id))]),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale.extend(point.id for point in points if point.id not in expected)
            if offset is None:
                break
        if stale:
            self.client.delete(collection_name=self.collection_name, points=stale, wait=True)
        return len(stale)
