import json, os, sys, time, requests, numpy as np
import chromadb
from chromadb.config import Settings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.config import Config


def get_embedding(text):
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


def load_kegg_data():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "kegg_pathways.json")
    if not os.path.exists(path):
        print(f"KEGG data not found at {path}")
        print("Run 'python fetch_kegg.py' first.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_from_kegg(incremental=False, mock=False):
    Config.validate()

    persist_dir = Config.CHROMA_PERSIST_DIR
    os.makedirs(persist_dir, exist_ok=True)
    print(f"ChromaDB persist dir: {persist_dir}")

    client = chromadb.PersistentClient(
        path=persist_dir, settings=Settings(anonymized_telemetry=False)
    )

    # Get or create collection
    if incremental:
        try:
            collection = client.get_collection("go_kegg_kb")
            existing_ids = set(collection.get()["ids"])
            print(f"Existing collection: {len(existing_ids)} entries")
        except ValueError:
            collection = client.create_collection(name="go_kegg_kb", metadata={"hnsw:space": "cosine"})
            existing_ids = set()
    else:
        try:
            client.delete_collection("go_kegg_kb")
        except ValueError:
            pass
        collection = client.create_collection(name="go_kegg_kb", metadata={"hnsw:space": "cosine"})
        existing_ids = set()

    # Load KEGG data
    kegg_data = load_kegg_data()
    new_entries = [e for e in kegg_data if e["id"] not in existing_ids]
    print(f"KEGG total: {len(kegg_data)}, new: {len(new_entries)}, existing: {len(existing_ids)}")

    if not new_entries:
        print("No new entries to add.")
        return

    # Process in batches
    batch_size = Config.BATCH_SIZE
    all_ids, all_embeddings, all_metadatas, all_documents = [], [], [], []

    for i, entry in enumerate(new_entries):
        doc = f"{entry['name']}. {entry['description']}"
        metadata = {
            "id": entry["id"],
            "name": entry["name"],
            "type": "KEGG",
            "category": entry.get("class", ""),
            "genes": ",".join(entry.get("genes", [])[:50]),
            "gene_count": len(entry.get("genes", [])),
        }
        all_ids.append(entry["id"])
        all_documents.append(doc)
        all_metadatas.append(metadata)

        if len(all_ids) >= batch_size or i == len(new_entries) - 1:
            print(f"  Embedding {len(all_ids)} items...")
            if mock:
                for _ in range(len(all_ids)):
                    all_embeddings.append(np.random.rand(768).tolist())
            else:
                for doc in all_documents:
                    emb = get_embedding(doc)
                    all_embeddings.append(emb)

            collection.add(
                ids=all_ids, embeddings=all_embeddings,
                metadatas=all_metadatas, documents=all_documents
            )
            print(f"  Written {len(all_ids)} KEGG entries")
            all_ids, all_embeddings, all_metadatas, all_documents = [], [], [], []

    # Update raw_kb.json (append new entries)
    raw_path = os.path.join(os.path.dirname(persist_dir), "raw_kb.json")
    if incremental and os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        existing_raw_ids = set(e["id"] for e in raw_data)
    else:
        raw_data = []
        existing_raw_ids = set()

    for entry in new_entries:
        if entry["id"] not in existing_raw_ids:
            raw_data.append({
                "id": entry["id"],
                "name": entry["name"],
                "type": "KEGG",
                "category": entry.get("class", ""),
                "description": f"{entry['name']}. {entry['description']}",
            })

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_data, f, ensure_ascii=False, indent=2)
    print(f"Raw KB saved: {raw_path} ({len(raw_data)} entries)")

    print(f"KEGG import complete! Added {len(new_entries)} new entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    build_from_kegg(incremental=args.incremental, mock=args.mock)
