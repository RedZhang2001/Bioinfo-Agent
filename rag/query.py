import json
import os
import re
from typing import Dict, List, Optional

from rag.config import Config
from rag.retriever import MultiRecallRetriever


class QueryEngine:
   """Query engine: retrieve + LLM summarize"""

   def __init__(self, mock_embedding=False, use_reranker=False):
       self.retriever = MultiRecallRetriever(mock_embedding=mock_embedding, use_reranker=use_reranker)

   def _translate_to_english(self, text: str) -> str:
       """Translate Chinese query to English, preserve GO/KEGG IDs"""
       if not re.search(r"[\u4e00-\u9fff]", text):
           return text
       prompt = (
           "Translate the following to English. Keep GO:xxxxxx and sscxxxxx IDs exactly as they are. Output only the translation, nothing else.\n\n"
           f"{text}"
       )
       return self._call_llm(prompt, "You are a translator. Translate accurately.")

   def _preprocess_query(self, text: str) -> str:
       """Preprocess query: translate to English, protect IDs"""
       text = text.strip()[:2000]
       if not text:
           return ""
       text = self._translate_to_english(text)
       text = re.sub(r"go:\d+", lambda m: m.group(0).upper(), text, flags=re.IGNORECASE)
       text = re.sub(r"ssc\d{5}", lambda m: m.group(0).upper(), text, flags=re.IGNORECASE)
       return text

   def _call_llm(self, prompt: str, system_prompt: str = "") -> str:
       import requests
       headers = {
           "Authorization": f"Bearer {Config.BAILIAN_API_KEY}",
           "Content-Type": "application/json"
       }
       payload = {"model": Config.BAILIAN_MODEL, "messages": []}
       if system_prompt:
           payload["messages"].append({"role": "system", "content": system_prompt})
       payload["messages"].append({"role": "user", "content": prompt})
       resp = requests.post(
           f"{Config.BAILIAN_BASE_URL}/chat/completions",
           headers=headers, json=payload, timeout=60
       )
       resp.raise_for_status()
       return resp.json()["choices"][0]["message"]["content"]

   def _format_results(self, results: List[Dict]) -> str:
       lines = []
       for i, r in enumerate(results, 1):
           lines.append(f"[{i}] {r['type']}: {r['name']} (ID: {r['id']})")
           lines.append(f"    Score: {r['score']}")
           lines.append(f"    Category: {r['category']}")
           lines.append(f"    Description: {r['description'][:500]}")
           lines.append("")
       return "\n".join(lines)

   def query(self, user_input: str, top_k: int = 10, gene_list: Optional[List[str]] = None) -> Dict:
       processed = self._preprocess_query(user_input)
       results = self.retriever.search(processed, top_k=top_k)
       if not results:
           system_prompt = "You are a pig genomics expert. Answer briefly."
           prompt = "User question: " + user_input + "The knowledge base does not contain sufficient information on this topic. Please state this clearly."
           print("Generating report via LLM...")
           report = self._call_llm(prompt, system_prompt)
           return {"results": [], "report": report}
       context = self._format_results(results)
       gene_context = ""
       if gene_list:
           gene_context = f"\nRelated gene list: {', '.join(gene_list[:50])}\n"
       system_prompt = (
           "You are a pig genomics and functional annotation expert. "
           "Based on the retrieved GO/KEGG entries, provide a professional and concise answer. "
           "If information is insufficient, state that clearly.\n"
           "Output requirements:\n"
           "1. Gene names must use standard symbols (e.g., MAPK, not Mapk).\n"
           "2. Pathway names must use standard KEGG/GO names.\n"
           "3. Every entry mentioned must include its ID (e.g., GO:0007411, ssc04020).\n"
           "4. Use Markdown format with headings for readability.\n"
           "5. If the user asks about a specific type (e.g., KEGG pathways only), prioritize that type.\n"
       )
       prompt = (
           f"User question: {user_input}\n"
           f"{gene_context}"
           f"\nRetrieved GO/KEGG entries:\n{context}\n"
           f"\nPlease organize the above information to answer the user's question. "
           f"Include the entry IDs, descriptions, and explain their biological significance "
           f"in the context of pig genomics."
       )
       print("Generating report via LLM...")
       report = self._call_llm(prompt, system_prompt)
       return {"results": results, "report": report}

   def debug_query(self, user_input: str, top_k: int = 5) -> Dict:
       processed = self._preprocess_query(user_input)
       if not processed:
           return {"results": [], "report": "[DEBUG] Empty query"}
       results = self.retriever.search(processed, top_k=top_k)
       return {"results": results, "report": "[DEBUG] LLM summarization skipped"}


def interactive_mode():
   engine = QueryEngine()
   print("Genome RAG Agent - Interactive Mode")
   print("Type 'exit' to quit, 'debug' to toggle debug mode\n")
   debug = False
   while True:
       try:
           user_input = input(">>> ").strip()
       except (EOFError, KeyboardInterrupt):
           print("\nBye!")
           break
       if not user_input:
           continue
       if user_input.lower() == "exit":
           break
       if user_input.lower() == "debug":
           debug = not debug
           print(f"Debug mode: {'ON' if debug else 'OFF'}")
           continue
       if debug:
           result = engine.debug_query(user_input)
           for r in result["results"]:
               print(f"\n--- {r['type']}: {r['name']} (score: {r['score']}) ---")
               print(r["description"][:300])
       else:
           result = engine.query(user_input)
           print(f"\n{'='*60}")
           print(result["report"])
           print(f"{'='*60}\n")
