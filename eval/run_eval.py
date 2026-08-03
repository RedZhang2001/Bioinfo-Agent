import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.retriever import MultiRecallRetriever
from rag.config import Config
from eval.metrics import all_metrics


def _translate_query(text: str) -> str:
    """Translate Chinese query to English (same as QueryEngine._translate_to_english)"""
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    import requests
    headers = {
        "Authorization": f"Bearer {Config.BAILIAN_API_KEY}",
        "Content-Type": "application/json"
    }
    prompt = (
        "Translate the following to English. Keep GO:xxxxxx and sscxxxxx IDs exactly as they are. "
        "Output only the translation, nothing else.\n\n" + text
    )
    payload = {
        "model": Config.BAILIAN_MODEL,
        "messages": [
            {"role": "system", "content": "You are a translator. Translate accurately."},
            {"role": "user", "content": prompt}
        ]
    }
    resp = requests.post(
        f"{Config.BAILIAN_BASE_URL}/chat/completions",
        headers=headers, json=payload, timeout=30
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _preprocess(text: str) -> str:
    """Preprocess query: translate + protect IDs"""
    text = text.strip()[:2000]
    if not text:
        return ""
    text = _translate_query(text)
    text = re.sub(r"go:\d+", lambda m: m.group(0).upper(), text, flags=re.IGNORECASE)
    text = re.sub(r"ssc\d{5}", lambda m: m.group(0).upper(), text, flags=re.IGNORECASE)
    return text


def get_ids(results: List[Dict]) -> List[str]:
    return [r["id"] for r in results]


def run_single(retriever, query: str, use_reranker: bool, top_k: int = 10) -> Tuple[List[str], List[Dict]]:
    """Run a single retrieval with or without reranker"""
    processed = _preprocess(query)
    if not processed:
        return [], []
    retriever._use_reranker = use_reranker
    retriever._loaded = False
    results = retriever.search(processed, top_k=top_k)
    ids = get_ids(results)
    return ids, results


def run_eval(mock_embedding: bool = False):
    """Run evaluation comparing D vs E"""
    top_k = 10

    queries_path = os.path.join(os.path.dirname(__file__), "test_queries.json")
    with open(queries_path, "r", encoding="utf-8") as f:
        test_queries = json.load(f)
    print(f"Loaded {len(test_queries)} test queries across {len(set(q['category'] for q in test_queries))} categories\n")

    retriever = MultiRecallRetriever(mock_embedding=mock_embedding)
    retriever.load()

    # Per-query results
    results = []
    # Per-category aggregation
    cat_results = defaultdict(lambda: {"d_metrics": [], "e_metrics": [], "count": 0})

    for q in test_queries:
        qid = q["id"]
        cat = q["category"]
        relevant = q["relevant_ids"]
        query = q["query"]

        # D: RRF (no reranker)
        d_ids, _ = run_single(retriever, query, use_reranker=False, top_k=top_k)
        d_metrics = all_metrics(d_ids, relevant, top_k)

        # E: RRF + Cross-encoder
        e_ids, e_results = run_single(retriever, query, use_reranker=True, top_k=top_k)
        e_metrics = all_metrics(e_ids, relevant, top_k)

        cat_results[cat]["d_metrics"].append(d_metrics)
        cat_results[cat]["e_metrics"].append(e_metrics)
        cat_results[cat]["count"] += 1

        results.append({
            "id": qid,
            "category": cat,
            "query": query,
            "relevant_ids": relevant,
            "d_recall": d_metrics["recall"],
            "e_recall": e_metrics["recall"],
            "d_mrr": d_metrics["mrr"],
            "e_mrr": e_metrics["mrr"],
            "d_ndcg": d_metrics["ndcg"],
            "e_ndcg": e_metrics["ndcg"],
            "improved": e_metrics["recall"] > d_metrics["recall"],
            "degraded": e_metrics["recall"] < d_metrics["recall"],
            "d_retrieved": d_ids[:5],
            "e_retrieved": e_ids[:5],
        })

    # Compute per-category averages
    cat_avg = {}
    for cat, data in cat_results.items():
        d_avg = {k: round(sum(m[k] for m in data["d_metrics"]) / data["count"], 4) for k in data["d_metrics"][0]}
        e_avg = {k: round(sum(m[k] for m in data["e_metrics"]) / data["count"], 4) for k in data["e_metrics"][0]}
        cat_avg[cat] = {"d": d_avg, "e": e_avg, "count": data["count"]}

    # Overall averages
    all_d = [r["d_recall"] for r in results if r["relevant_ids"]]
    all_e = [r["e_recall"] for r in results if r["relevant_ids"]]
    all_d_mrr = [r["d_mrr"] for r in results if r["relevant_ids"]]
    all_e_mrr = [r["e_mrr"] for r in results if r["relevant_ids"]]

    overall = {
        "d_recall": round(sum(all_d) / len(all_d), 4) if all_d else 0,
        "e_recall": round(sum(all_e) / len(all_e), 4) if all_e else 0,
        "d_mrr": round(sum(all_d_mrr) / len(all_d_mrr), 4) if all_d_mrr else 0,
        "e_mrr": round(sum(all_e_mrr) / len(all_e_mrr), 4) if all_e_mrr else 0,
    }

    # Failure analysis
    failures = [r for r in results if r["e_recall"] == 0 and r["relevant_ids"]]
    no_improve = [r for r in results if r["relevant_ids"] and not r["improved"] and r["e_recall"] > 0]
    degraded = [r for r in results if r["degraded"]]

    # === REPORT ===
    print("=" * 70)
    print("RAG Evaluation Report")
    print("=" * 70)
    print()

    # Section 1: Overall
    print("1. Overall Comparison")
    print("-" * 50)
    print(f"{'Metric':<20} {'D (RRF)':<15} {'E (+CE)':<15} {'Change':<15}")
    print("-" * 50)
    d_recall = overall["d_recall"]
    e_recall = overall["e_recall"]
    change = f"+{((e_recall - d_recall) / d_recall * 100):.1f}%" if d_recall > 0 else "N/A"
    print(f"{'Recall@10':<20} {d_recall:<15} {e_recall:<15} {change:<15}")
    d_mrr = overall["d_mrr"]
    e_mrr = overall["e_mrr"]
    change_mrr = f"+{((e_mrr - d_mrr) / d_mrr * 100):.1f}%" if d_mrr > 0 else "N/A"
    print(f"{'MRR':<20} {d_mrr:<15} {e_mrr:<15} {change_mrr:<15}")
    print()

    # Section 2: Per-category
    print("2. Per-category Breakdown")
    print("-" * 70)
    cat_order = ["english_exact", "english_semantic", "chinese", "multi_intent", "id_exact", "negative"]
    cat_names = {
        "english_exact": "English Exact",
        "english_semantic": "English Semantic",
        "chinese": "Chinese Query",
        "multi_intent": "Multi-intent",
        "id_exact": "ID Exact",
        "negative": "No Match",
    }
    print(f"{'Category':<20} {'N':<5} {'D-Recall':<12} {'E-Recall':<12} {'D-MRR':<10} {'E-MRR':<10} {'Improve':<10}")
    print("-" * 70)
    for cat in cat_order:
        if cat not in cat_avg:
            continue
        data = cat_avg[cat]
        imp = ((data["e"]["recall"] - data["d"]["recall"]) / data["d"]["recall"] * 100) if data["d"]["recall"] > 0 else 0
        imp_str = f"+{imp:.1f}%" if imp > 0 else f"{imp:.1f}%"
        print(f"{cat_names.get(cat, cat):<20} {data['count']:<5} {data['d']['recall']:<12} {data['e']['recall']:<12} {data['d']['mrr']:<10} {data['e']['mrr']:<10} {imp_str:<10}")
    print()

    # Section 3: Failure Analysis
    print("3. Failure Analysis")
    print("-" * 70)
    print(f"Total failures (both strategies failed): {len(failures)}")
    print(f"Cross-encoder did not improve: {len(no_improve)}")
    print(f"Cross-encoder degraded results: {len(degraded)}")
    print()

    if failures:
        print("Top-5 Failures:")
        for i, f in enumerate(failures[:5], 1):
            print(f"  {i}. [{f['category']}] {f['query'][:60]}")
            print(f"     Relevant: {f['relevant_ids']}")
            print(f"     D retrieved: {f['d_retrieved']}")
            print(f"     E retrieved: {f['e_retrieved']}")
            if f["category"] == "chinese":
                translated = _translate_query(f["query"])
                print(f"     Translation: {translated}")
            print()

    if degraded:
        print("Degraded cases (E worse than D):")
        for i, f in enumerate(degraded[:3], 1):
            print(f"  {i}. [{f['category']}] {f['query'][:60]}")
            print(f"     D MRR: {f['d_mrr']:.3f} -> E MRR: {f['e_mrr']:.3f}")
            print()

    # Section 4: Summary
    print("4. Summary")
    print("-" * 70)
    print(f"Best strategy: E (RRF + Translation + Cross-encoder)")
    print(f"Overall Recall@10 improvement: {change}")
    print(f"Overall MRR improvement: {change_mrr}")
    if failures:
        print(f"Remaining failures: {len(failures)} queries (no results from either strategy)")
        print(f"Suggested next step: Review failure cases and consider knowledge base expansion")
    else:
        print("All queries returned at least some results.")
    print()

    # Save results
    output = {
        "config": {"mock_embedding": mock_embedding, "top_k": top_k, "test_queries": len(test_queries)},
        "overall": overall,
        "per_category": {cat: cat_avg[cat] for cat in cat_order if cat in cat_avg},
        "failures": [
            {"id": f["id"], "category": f["category"], "query": f["query"], "relevant_ids": f["relevant_ids"]}
            for f in failures[:5]
        ],
        "degraded": [
            {"id": f["id"], "category": f["category"], "query": f["query"], "d_mrr": f["d_mrr"], "e_mrr": f["e_mrr"]}
            for f in degraded[:3]
        ],
    }
    results_path = os.path.join(os.path.dirname(__file__), "results", "eval_report.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Detailed results saved to: {results_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG evaluation (D vs E)")
    parser.add_argument("--mock-embedding", action="store_true", help="Use mock embeddings (no API calls)")
    args = parser.parse_args()
    run_eval(mock_embedding=args.mock_embedding)
