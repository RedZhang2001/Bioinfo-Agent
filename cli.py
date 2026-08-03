#!/usr/bin/env python3
"""
Genome RAG Agent - CLI entry point

Usage:
    python cli.py build              # Build knowledge base
    python cli.py build --mock       # Build with mock data
    python cli.py query "axon guidance"  # Search and generate report
    python cli.py query --debug "insulin"  # Debug mode
    python cli.py query --genes "GENE1,GENE2" "calcium"  # With gene list
    python cli.py interactive        # Interactive mode
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Genome RAG Agent - Genomic functional annotation retrieval system"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    build_parser = subparsers.add_parser("build", help="Build knowledge base")
    build_parser.add_argument("--mock", action="store_true",
                              help="Use mock data (no API call)")
    build_parser.add_argument("--kegg", action="store_true",
                              help="Import KEGG pathways from data/kegg_pathways.json")
    build_parser.add_argument("--incremental", action="store_true",
                              help="Only add new entries, skip existing ones")

    query_parser = subparsers.add_parser("query", help="Search knowledge base")
    query_parser.add_argument("query_text", nargs="?", default="",
                              help="Query text")
    query_parser.add_argument("--debug", action="store_true",
                              help="Debug mode: retrieve only, no LLM")
    query_parser.add_argument("--rerank", action="store_true", help="Enable Cross-encoder re-ranking")
    query_parser.add_argument("--mock-embedding", action="store_true",
                              help="Use mock embedding (no API call)")
    query_parser.add_argument("--genes", type=str, default="",
                              help="Gene list, comma separated")
    query_parser.add_argument("--top-k", type=int, default=10,
                              help="Number of results (default: 10)")

    subparsers.add_parser("interactive", help="Interactive query mode")

    args = parser.parse_args()

    if args.command == "build":
        if args.kegg:
            from rag.build_kegg import build_from_kegg
            build_from_kegg(incremental=args.incremental, mock=args.mock)
        else:
            from rag.build_kb import build_knowledge_base
            build_knowledge_base(mock=args.mock)

    elif args.command == "query":
        from rag.query import QueryEngine
        engine = QueryEngine(mock_embedding=args.mock_embedding, use_reranker=args.rerank)
        gene_list = None
        if args.genes:
            gene_list = [g.strip() for g in args.genes.split(",") if g.strip()]
        if args.query_text and args.query_text.strip():
            if args.debug:
                result = engine.debug_query(args.query_text, top_k=args.top_k)
                print(f"\nResults for: {args.query_text}")
                print("=" * 60)
                for r in result["results"]:
                    print(f"\n[{r['type']}] {r['name']} (ID: {r['id']})")
                    print(f"    Score: {r['score']} | Category: {r['category']}")
                    print(f"    {r['description'][:400]}...")
            else:
                result = engine.query(
                    args.query_text, top_k=args.top_k, gene_list=gene_list
                )
                print(f"\n{'=' * 60}")
                print(result["report"])
                print("=" * 60)
        else:
            print("Please enter a valid query.")

    elif args.command == "interactive":
        from rag.query import interactive_mode
        interactive_mode()

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
