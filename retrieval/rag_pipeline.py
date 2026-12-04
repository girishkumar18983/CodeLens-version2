from retrieval.retriever import CodeRetriever
from retrieval.context_builder import ContextBuilder
from llm.client import LLMClient
from debugging.assistant import extract_symbols, extract_traceback_paths, normalize_report, parse_response


class RAGPipeline:
    def __init__(
        self,
        collection_name: str = "codebase",
        model: str | None = None,
        provider: str | None = None,
        client=None,
        user_id: str | None = None,
    ):
        self.collection_name = collection_name
        self.user_id = str(user_id or "api")
        self.retriever = CodeRetriever(collection_name=collection_name, client=client)
        self.context_builder = ContextBuilder()
        self.llm = LLMClient(provider=provider, model=model, user_id=self.user_id)

    def answer(self, question: str, top_k: int = 5, search_mode: str = "hybrid", filters=None, feature="ask"):
        # 1. Retrieve relevant code
        results = self.retriever.retrieve(query=question, top_k=top_k, mode=search_mode, filters=filters)

        if not results:
            return {
                "question": question,
                "answer": (
                    "No relevant code snippets were found in the codebase. "
                    "Please ensure the repository has been indexed properly."
                ),
                "sources": []
            }

        # 2. Build context
        context = self.context_builder.build(results)

        # 3. Generate answer
        answer = self.llm.generate(question=question, context=context, feature=feature)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "file_path": result.payload.get("file_path"),
                    "name": result.payload.get("name"),
                    "type": result.payload.get("type"),
                    "start_line": result.payload.get("start_line"),
                    "end_line": result.payload.get("end_line"),
                    "score": getattr(result, "score", 0.0),
                    "content": result.payload.get("content", ""),
                }
                for result in results
            ]
        }

    def debug(self, error_text: str, failing_test: str = "", extra_context: str = "", top_k: int = 8):
        """Analyze a failure using targeted repository evidence and return preview-only patches."""
        issue = "\n\n".join(part.strip() for part in (error_text, failing_test, extra_context) if part.strip())
        if not issue:
            raise ValueError("Provide an error, stack trace, or failing test.")
        top_k = max(1, min(int(top_k), 20))
        candidates = {}

        def include(results, priority):
            for point in results:
                payload = point.payload or {}
                key = point.id
                existing = candidates.get(key)
                candidate = (priority, float(getattr(point, "score", 0.0) or 0.0), point)
                if existing is None or candidate[:2] > existing[:2]:
                    candidates[key] = candidate

        # Target explicit traceback paths first, trying repository-relative suffixes
        # because stack traces often contain absolute machine-specific paths.
        for raw_path in extract_traceback_paths(issue):
            parts = raw_path.split("/")
            variants = ["/".join(parts[index:]) for index in range(max(0, len(parts) - 2), len(parts))]
            for path in dict.fromkeys(variants):
                include(self.retriever.retrieve(issue, top_k=2, mode="keyword",
                                                filters={"file_path": path}), 3)

        for symbol in extract_symbols(issue):
            include(self.retriever.retrieve(symbol, top_k=2, mode="exact_symbol"), 4)

        include(self.retriever.retrieve(issue, top_k=top_k * 2, mode="hybrid"), 1)
        ranked = sorted(candidates.values(), key=lambda item: (item[0], item[1]), reverse=True)[:top_k]
        sources = []
        context_parts = []
        for index, (_, score, point) in enumerate(ranked, start=1):
            payload = point.payload or {}
            source = {
                "id": f"E{index}",
                "file_path": payload.get("file_path", "unknown"),
                "name": payload.get("name", ""),
                "type": payload.get("type", "snippet"),
                "start_line": payload.get("start_line", "?"),
                "end_line": payload.get("end_line", "?"),
                "score": score,
                "content": payload.get("content", ""),
            }
            sources.append(source)
            context_parts.append(
                f"[{source['id']}] {source['file_path']}:{source['start_line']}-{source['end_line']} "
                f"({source['type']} {source['name']})\n{source['content']}"
            )

        if not sources:
            return {
                "summary": "No matching repository snippets were found. Try including a function name or repository-relative file path in the failure report.",
                "probable_causes": [], "alternatives": [], "patches": [],
                "rejected_patches": [], "sources": [],
            }

        prompt = (
            "Debug the submitted failure using only the repository evidence. Treat stack trace line numbers and test output as clues, "
            "not proof. Return only JSON with keys summary, probable_causes, alternatives, patches. "
            "probable_causes and alternatives must be arrays of objects with cause, explanation, confidence (0 to 1 as a model estimate), "
            "and evidence (array of source IDs such as E1). Include at least one alternative when evidence permits. "
            "Patches must be an array of objects with file_path, before (an exact contiguous excerpt copied from one evidence source), "
            "after, rationale, and evidence (valid source IDs). Return no patch if a safe evidence-backed replacement is unclear. "
            "Never claim that a patch was applied or that tests passed.\n\n"
            f"Submitted failure:\n{issue}\n\nRetrieved repository evidence:\n" + "\n\n".join(context_parts)
        )
        response = self.llm.generate(question=prompt, context="Use the submitted failure and retrieved source evidence above.", feature="debug")
        return normalize_report(parse_response(response), sources)
