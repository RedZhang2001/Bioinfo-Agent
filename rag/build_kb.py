import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

from rag.config import Config


GO_ENTRIES = [
    {"id": "GO:0015629",  "name": "actin cytoskeleton organization",              "category": "biological_process"},
    {"id": "GO:0007399",  "name": "nervous system development",                   "category": "biological_process"},
    {"id": "GO:0001843",  "name": "neural tube closure",                          "category": "biological_process"},
    {"id": "GO:0098609",  "name": "cell-cell adhesion",                           "category": "biological_process"},
    {"id": "GO:0050804",  "name": "modulation of chemical synaptic transmission", "category": "biological_process"},
    {"id": "GO:0007612",  "name": "learning",                                     "category": "biological_process"},
    {"id": "GO:0000902",  "name": "cell morphogenesis",                           "category": "biological_process"},
    {"id": "GO:0035249",  "name": "synaptic transmission, glutamatergic",         "category": "biological_process"},
    {"id": "GO:0007156",  "name": "homophilic cell-cell adhesion",                "category": "biological_process"},
    {"id": "GO:0006897",  "name": "endocytosis",                                  "category": "biological_process"},
    {"id": "GO:0007420",  "name": "brain development",                            "category": "biological_process"},
    {"id": "GO:0007018",  "name": "microtubule-based movement",                   "category": "biological_process"},
    {"id": "GO:0043547",  "name": "regulation of GTPase activity",                "category": "biological_process"},
    {"id": "GO:0007411",  "name": "axon guidance",                                "category": "biological_process"},
    {"id": "GO:0001975",  "name": "negative regulation of cAMP/PKA signal transduction", "category": "biological_process"},
    {"id": "GO:0050808",  "name": "synapse organization",                          "category": "biological_process"},
    {"id": "GO:0008360",  "name": "regulation of cell shape",                      "category": "biological_process"},
    {"id": "GO:0001764",  "name": "neuron migration",                              "category": "biological_process"},
    {"id": "GO:0035725",  "name": "sodium ion transmembrane transport",            "category": "biological_process"},
    {"id": "GO:0007417",  "name": "central nervous system development",            "category": "biological_process"},
    {"id": "GO:0016339",  "name": "cell-cell adhesion mediated by cadherin",       "category": "biological_process"},
    {"id": "GO:0001822",  "name": "kidney development",                            "category": "biological_process"},
    {"id": "GO:0006468",  "name": "protein phosphorylation",                       "category": "biological_process"},
    {"id": "GO:0001508",  "name": "neuronal action potential",                     "category": "biological_process"},
    {"id": "GO:0008589",  "name": "regulation of smoothened signaling pathway",    "category": "biological_process"},
    {"id": "GO:0007651",  "name": "neuromuscular process controlling balance",     "category": "biological_process"},
    {"id": "GO:0008283",  "name": "cell population proliferation",                 "category": "biological_process"},
]

KEGG_ENTRIES = [
    {"id": "ssc04360", "name": "Axon guidance",                                        "category": "Organismal Systems"},
    {"id": "ssc04820", "name": "Cytoskeleton in muscle cells",                         "category": "Cellular Processes"},
    {"id": "ssc04680", "name": "IgSF CAM signaling",                                   "category": "Immune System"},
    {"id": "ssc04911", "name": "Insulin secretion",                                     "category": "Endocrine System"},
    {"id": "ssc05412", "name": "Arrhythmogenic right ventricular cardiomyopathy",       "category": "Cardiovascular Disease"},
    {"id": "ssc00230", "name": "Purine metabolism",                                     "category": "Metabolism"},
    {"id": "ssc04022", "name": "cGMP-PKG signaling pathway",                            "category": "Signal Transduction"},
    {"id": "ssc04261", "name": "Adrenergic signaling in cardiomyocytes",                "category": "Cardiovascular System"},
    {"id": "ssc04720", "name": "Long-term potentiation",                                "category": "Nervous System"},
    {"id": "ssc04961", "name": "Endocrine and other factor-regulated calcium reabsorption", "category": "Endocrine System"},
    {"id": "ssc04724", "name": "Glutamatergic synapse",                                 "category": "Nervous System"},
    {"id": "ssc04020", "name": "Calcium signaling pathway",                             "category": "Signal Transduction"},
    {"id": "ssc04510", "name": "Focal adhesion",                                        "category": "Cellular Processes"},
]

ALL_ENTRIES = GO_ENTRIES + KEGG_ENTRIES
def call_llm(prompt, system_prompt=""):
    """调用百炼 API 生成文本"""
    import requests
    from rag.config import Config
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


def generate_description(entry):
    """为单个 GO/KEGG 条目生成详细描述"""
    system_prompt = "你是一位猪基因组学与功能注释专家。请用英文生成条目描述，语言专业、准确。"
    entry_type = "GO term" if entry["id"].startswith("GO:") else "KEGG pathway"
    prompt = f"""Generate a comprehensive description of the following {entry_type} for pig genomics research.

ID: {entry["id"]}
Name: {entry["name"]}
Category: {entry["category"]}

Please include:
1. What this term/pathway means and its biological function
2. Key genes involved (use pig gene symbols where known, otherwise mammalian orthologs)
3. Its relevance to pig production traits, health, or disease
4. Related GO terms or KEGG pathways
5. Any known associations with pig economic traits (e.g., growth, reproduction, meat quality, disease resistance)

Write 3-5 concise paragraphs. Focus on pig-specific information when possible."""
    return call_llm(prompt, system_prompt)


def generate_mock_description(entry):
    """生成模拟描述（用于测试流程）"""
    prefix = "GO" if entry["id"].startswith("GO:") else "KEGG"
    return (
        f"[MOCK] {prefix} term: {entry['name']} "
        f"(ID: {entry['id']}). Category: {entry['category']}. "
        f"This term involves key regulatory genes relevant to pig production traits."
    )


def get_embedding(text):
    """调用百炼 embedding API 获取文本向量"""
    import requests
    from rag.config import Config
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


def build_knowledge_base(mock=False):
    """构建知识库主流程"""
    import chromadb
    import numpy as np
    from chromadb.config import Settings
    from rag.config import Config

    if not mock:
        Config.validate()

    persist_dir = Config.CHROMA_PERSIST_DIR
    os.makedirs(persist_dir, exist_ok=True)
    print(f"ChromaDB persist dir: {persist_dir}")

    client = chromadb.PersistentClient(
        path=persist_dir, settings=Settings(anonymized_telemetry=False)
    )

    try:
        client.delete_collection("go_kegg_kb")
        print("Deleted old collection")
    except (ValueError, chromadb.errors.NotFoundError):
        pass

    collection = client.create_collection(
        name="go_kegg_kb", metadata={"hnsw:space": "cosine"}
    )

    total = len(ALL_ENTRIES)
    print(f"Total entries: {total}")

    batch_size = Config.BATCH_SIZE
    all_ids, all_embeddings, all_metadatas, all_documents = [], [], [], []

    for i, entry in enumerate(ALL_ENTRIES):
        print(f"  [{i+1}/{total}] {entry['id']} - {entry['name']}...", end=" ")

        if mock:
            description = generate_mock_description(entry)
        else:
            description = generate_description(entry)
            time.sleep(1)

        print("OK")

        all_ids.append(entry["id"])
        all_documents.append(description)
        all_metadatas.append({
            "id": entry["id"],
            "name": entry["name"],
            "type": "GO" if entry["id"].startswith("GO:") else "KEGG",
            "category": entry["category"]
        })

        if len(all_ids) >= batch_size or i == total - 1:
            print(f"  Embedding and writing {len(all_ids)} items...")
            if mock:
                for _ in range(len(all_ids)):
                    all_embeddings.append(np.random.rand(768).tolist())
            else:
                for doc in all_documents:
                    all_embeddings.append(get_embedding(doc))

            collection.add(
                ids=all_ids, embeddings=all_embeddings,
                metadatas=all_metadatas, documents=all_documents
            )
            print(f"  Written {len(all_ids)} items to ChromaDB")
            all_ids, all_embeddings, all_metadatas, all_documents = [], [], [], []

    # Save raw text for BM25
    raw_path = os.path.join(os.path.dirname(persist_dir), "raw_kb.json")
    saved = collection.get()
    raw_data = []
    for entry in ALL_ENTRIES:
        idx = saved["ids"].index(entry["id"])
        raw_data.append({
            "id": entry["id"],
            "name": entry["name"],
            "type": "GO" if entry["id"].startswith("GO:") else "KEGG",
            "category": entry["category"],
            "description": saved["documents"][idx]
        })
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_data, f, ensure_ascii=False, indent=2)
    print(f"Raw KB saved: {raw_path}")

    print(f"Knowledge base built! {total} entries.")
    print("Run 'python cli.py query \"your question\"' to search.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build GO/KEGG knowledge base")
    parser.add_argument("--mock", action="store_true", help="Use mock data")
    args = parser.parse_args()
    build_knowledge_base(mock=args.mock)
