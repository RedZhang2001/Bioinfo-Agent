import math
from typing import Dict, List, Optional


def recall_at_k(retrieved: List[str], relevant: List[str], k: int = 10) -> float:
    """Recall@k: fraction of relevant items found in top-k"""
    top_k = set(retrieved[:k])
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits = top_k & relevant_set
    return len(hits) / len(relevant_set)


def precision_at_k(retrieved: List[str], relevant: List[str], k: int = 10) -> float:
    """Precision@k: fraction of top-k results that are relevant"""
    top_k = set(retrieved[:k])
    relevant_set = set(relevant)
    if not top_k:
        return 0.0
    hits = top_k & relevant_set
    return len(hits) / len(top_k)


def mrr(retrieved: List[str], relevant: List[str]) -> float:
    """Mean Reciprocal Rank: 1 / rank of first relevant item"""
    relevant_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int = 10) -> float:
    """NDCG@k: Normalized Discounted Cumulative Gain"""
    relevant_set = set(relevant)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant_set:
            dcg += 1.0 / math.log2(i + 2)
    idcg = 0.0
    for i in range(min(len(relevant), k)):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0


def all_metrics(retrieved: List[str], relevant: List[str], k: int = 10) -> Dict:
    """Compute all ranking metrics"""
    return {
        "recall": round(recall_at_k(retrieved, relevant, k), 4),
        "precision": round(precision_at_k(retrieved, relevant, k), 4),
        "mrr": round(mrr(retrieved, relevant), 4),
        "ndcg": round(ndcg_at_k(retrieved, relevant, k), 4),
    }


def faithfulness(answer: str, context: str, call_llm) -> float:
    """Check if answer is grounded in context (0-1)"""
    prompt = (
        "You are evaluating whether an answer is faithful to the given context.\n"
        "Score 0-1 based on: Does the answer only contain information from the context?\n\n"
        f"Context:\n{context[:2000]}\n\n"
        f"Answer:\n{answer[:1000]}\n\n"
        "Output only a number between 0 and 1."
    )
    try:
        result = call_llm(prompt, "You are a strict evaluator. Output only a number.")
        return max(0.0, min(1.0, float(result.strip())))
    except:
        return 0.0


def answer_relevance(question: str, answer: str, call_llm) -> float:
    """Check if answer addresses the question (0-1)"""
    prompt = (
        "You are evaluating answer relevance.\n"
        "Score 0-1 based on: Does the answer directly address the question?\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer[:1000]}\n\n"
        "Output only a number between 0 and 1."
    )
    try:
        result = call_llm(prompt, "You are a strict evaluator. Output only a number.")
        return max(0.0, min(1.0, float(result.strip())))
    except:
        return 0.0
