import json
import os as _os
import re
from typing import Dict, List, Optional, Tuple

from rag.config import Config



class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    def _load(self):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()

    def rerank(self, query, candidates, top_k=10):
        if not candidates:
            return candidates
        if self._model is None:
            self._load()
        import torch
        pairs = [(query, doc["description"][:512]) for doc in candidates]
        with torch.no_grad():
            inputs = self._tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
            outputs = self._model(**inputs)
            scores = outputs.logits.squeeze(-1).tolist()
        if not isinstance(scores, list):
            scores = [scores]
        for doc, score in zip(candidates, scores):
            doc["ce_score"] = round(float(score), 4)
        candidates.sort(key=lambda x: x["ce_score"], reverse=True)
        return candidates[:top_k]

class MultiRecallRetriever:
    """Multi-recall retriever: Dense + Sparse + RRF fusion"""

    def __init__(self, mock_embedding=False, use_reranker=False):
        self._mock_embedding = mock_embedding
        self._chroma_collection = None
        self._bm25 = None
        self._raw_docs = []
        self._loaded = False
        self._use_reranker = use_reranker
        self._reranker = None

    def _load_chroma(self):
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        self._chroma_collection = client.get_collection("go_kegg_kb")

    def _load_bm25(self):
        from rank_bm25 import BM25Okapi
        persist_dir = Config.CHROMA_PERSIST_DIR
        raw_path = _os.path.join(_os.path.dirname(persist_dir), "raw_kb.json")
        if not _os.path.exists(raw_path):
            msg = "Knowledge base file not found: " + raw_path + "\\n" + "Please run 'python cli.py build' first."
            raise FileNotFoundError(msg)
        with open(raw_path, "r", encoding="utf-8") as f:
            self._raw_docs = json.load(f)
        corpus = [doc["description"] for doc in self._raw_docs]
        tokenized = [self._tokenize(doc) for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)

    def _tokenize(self, text: str) -> List[str]:
        tokens = text.lower().split()
        return [t for t in tokens if len(t) > 1]

    def _get_embedding(self, text: str) -> List[float]:
        if self._mock_embedding:
            import random
            random.seed(hash(text) % (2**32))
            return [random.random() for _ in range(768)]
        import requests
        headers = {
            "Authorization": f"Bearer {Config.BAILIAN_API_KEY}",
            "Content-Type": "application/json"
        }
        resp = requests.post(
            f"{Config.BAILIAN_BASE_URL}/embeddings",
            headers=headers,
            json={"model": Config.BAILIAN_EMBEDDING_MODEL, "input": text},
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["embedding"]

    def _dense_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        query_emb = self._get_embedding(query)
        results = self._chroma_collection.query(
            query_embeddings=[query_emb],
            n_results=top_k
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        scores = [1.0 - d for d in distances]
        return list(zip(ids, scores))

    def _sparse_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._raw_docs[idx]["id"], float(scores[idx])))
        return results

    def _rrf_fusion(self, dense_results, sparse_results, k=60, top_k=10):
        id_to_rank = {}
        for rank, (doc_id, _) in enumerate(dense_results):
            id_to_rank[doc_id] = id_to_rank.get(doc_id, 0) + 1.0 / (k + rank + 1)
        for rank, (doc_id, _) in enumerate(sparse_results):
            id_to_rank[doc_id] = id_to_rank.get(doc_id, 0) + 1.0 / (k + rank + 1)
        sorted_ids = sorted(id_to_rank.items(), key=lambda x: x[1], reverse=True)
        return sorted_ids[:top_k]

    def load(self):
        self._load_chroma()
        self._load_bm25()
        self._loaded = True
        print(f"Retriever loaded: {len(self._raw_docs)} docs in KB")

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if not self._loaded:
            self.load()

        print("Dense search...")
        dense_results = self._dense_search(query, top_k * 2)
        if dense_results:
            print(f"  -> {len(dense_results)} results")
        else:
            print("  -> 0 results (Dense search returned empty)")

        print("Sparse search (BM25)...")
        sparse_results = self._sparse_search(query, top_k * 2)
        if sparse_results:
            print(f"  -> {len(sparse_results)} results")
        else:
            print("  -> 0 results (BM25 returned empty, using Dense only)")

        print("RRF fusion...")
        fused = self._rrf_fusion(dense_results, sparse_results, top_k=top_k)
        print(f"  -> {len(fused)} final results")

        if not fused:
            print("  [WARNING] No matching entries found in knowledge base")
            return []

        id_to_doc = {doc["id"]: doc for doc in self._raw_docs}
        results = []

        if self._use_reranker and fused:
            print("Cross-encoder re-ranking...")
            try:
                if self._reranker is None:
                    self._reranker = CrossEncoderReranker()
                candidates = []
                for doc_id, _ in fused:
                    doc = id_to_doc.get(doc_id, {})
                    candidates.append({"id": doc_id, "description": doc.get("description", "")})
                reranked = self._reranker.rerank(query, candidates, top_k=top_k)
                print(f"  -> re-ranked {len(reranked)} results")
                fused = [(doc["id"], doc.get("ce_score", 0)) for doc in reranked]
            except Exception as e:
                print(f"  [WARNING] Cross-encoder failed: {e}")
                print("  -> falling back to RRF fusion results")
        for doc_id, score in fused:
            doc = id_to_doc.get(doc_id, {})
            results.append({
                "id": doc_id,
                "name": doc.get("name", ""),
                "type": doc.get("type", ""),
                "category": doc.get("category", ""),
                "description": doc.get("description", ""),
                "score": round(score, 4)
            })
        return results
