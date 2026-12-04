import re
import hashlib
from embeddings.embedder import CodeEmbedder
from vector_store.qdrant_store import QdrantStore
from ingestion.pipeline import IngestionPipeline
from ingestion.chunker import chunk_fingerprint


def sanitize_collection_name(name: str) -> str:
    """
    Sanitize collection name to comply with Qdrant collection naming rules
    (lowercase alphanumeric, hyphens, and underscores).
    """
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name).strip("_").lower()
    return clean or "codebase"


class RepositoryIndexer:
    def __init__(self, collection_name: str = "codebase", client=None, user_id: str | None = None):
        self.collection_name = sanitize_collection_name(collection_name)
        self.user_id = str(user_id or "api")
        self.pipeline = IngestionPipeline()
        self.embedder = None
        self.store = QdrantStore(collection_name=self.collection_name, client=client)

    def index_repository(self, repo_url_or_path: str, recreate_collection: bool = False):
        from subscription.service import commit_repository, release_repository, reserve_repository

        result = self.pipeline.ingest(repo_url_or_path)
        chunks = result["chunks"]
        source_bytes = sum(int(item.get("size", 0)) for item in result["files"] if isinstance(item, dict))
        reservation = reserve_repository(getattr(self, "user_id", "api"), self.collection_name, source_bytes)
        try:
            if not chunks:
                repository_id = hashlib.sha256(result["repository_path"].encode("utf-8")).hexdigest()[:32]
                removed = self.store.delete_stale_chunks(repository_id, [])
                output = {
                    "repository_path": result["repository_path"], "files": len(result["files"]),
                    "chunks": 0, "collection_name": self.collection_name, "updated_chunks": 0,
                    "removed_chunks": removed, "source_fingerprint": result.get("source_fingerprint"),
                    "source_stat_token": result.get("source_stat_token"), "storage_bytes": source_bytes,
                }
                commit_repository(reservation)
                return output
            repository_id = hashlib.sha256(result["repository_path"].encode("utf-8")).hexdigest()[:32]
            for chunk in chunks:
                chunk["metadata"]["repository_id"] = repository_id
                chunk["source_hash"] = chunk_fingerprint(chunk)

            existing_hashes = {} if recreate_collection else self.store.get_existing_hashes(chunks)
            changed_chunks = [chunk for chunk in chunks
                              if existing_hashes.get(chunk["chunk_id"]) != chunk["source_hash"]]
            if changed_chunks and self.embedder is None:
                self.embedder = CodeEmbedder()
            embeddings = self.embedder.embed([chunk["content"] for chunk in changed_chunks]) if changed_chunks else []

            if changed_chunks:
                self.store.create_collection(vector_size=len(embeddings[0]), recreate=recreate_collection)
                self.store.add_chunks(changed_chunks, embeddings)
            elif self.collection_name in self.store.list_collections():
                self.store.ensure_search_indexes()
            else:
                raise RuntimeError("No changed chunks were found but the target collection does not exist.")
            removed = self.store.delete_stale_chunks(repository_id, [chunk["chunk_id"] for chunk in chunks])

            output = {
                "repository_path": result["repository_path"], "files": len(result["files"]),
                "chunks": len(chunks), "collection_name": self.collection_name,
                "updated_chunks": len(changed_chunks), "removed_chunks": removed,
                "source_fingerprint": result.get("source_fingerprint"),
                "source_stat_token": result.get("source_stat_token"), "storage_bytes": source_bytes,
            }
            commit_repository(reservation)
            return output
        except Exception:
            release_repository(reservation)
            raise
