import json, os, re, time, requests

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BASE_URL = "https://rest.kegg.jp"


def fetch_list():
    resp = requests.get(f"{BASE_URL}/list/pathway/ssc", timeout=15)
    pathways = []
    for line in resp.text.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) >= 2:
            pid = parts[0]
            name = parts[1].split(" - ")[0] if " - " in parts[1] else parts[1]
            pathways.append({"id": pid, "name": name})
    return pathways


def parse_kegg(text):
    lines = text.split("\n")
    result = {"id": "", "name": "", "description": "", "class": "", "genes": [], "compounds": [], "rel_pathways": []}

    current_section = None
    desc_lines = []
    gene_lines = []
    compound_lines = []
    rel_pathway_lines = []

    for line in lines:
        stripped = line.rstrip()
        if stripped and not line.startswith(" "):
            key = stripped.split()[0]
            current_section = key
            if key == "ENTRY":
                result["id"] = stripped.split()[1]
            elif key == "NAME":
                result["name"] = stripped[5:].strip()
            elif key == "DESCRIPTION":
                desc_lines.append(stripped[12:].strip())
            elif key == "CLASS":
                result["class"] = stripped[6:].strip()
            elif key == "GENE":
                gene_lines.append(stripped[5:].strip())
            elif key == "COMPOUND":
                compound_lines.append(stripped[9:].strip())
            elif key == "REL_PATHWAY":
                rel_pathway_lines.append(stripped[12:].strip())
            continue
        if current_section == "DESCRIPTION":
            desc_lines.append(stripped.strip())
        elif current_section == "GENE":
            gene_lines.append(stripped.strip())
        elif current_section == "COMPOUND":
            compound_lines.append(stripped.strip())
        elif current_section == "REL_PATHWAY":
            rel_pathway_lines.append(stripped.strip())

    result["description"] = " ".join(desc_lines).strip()

    gene_symbols = []
    for g in gene_lines:
        parts = g.split()
        if len(parts) >= 2:
            symbol = parts[1].rstrip(";")
            if not symbol.startswith("[KO:"):
                gene_symbols.append(symbol)
            elif len(parts) >= 3:
                symbol = parts[2].rstrip(";")
                if not symbol.startswith("["):
                    gene_symbols.append(symbol)
    result["genes"] = gene_symbols

    result["compounds"] = [c.strip() for c in compound_lines if c.strip()]
    result["rel_pathways"] = [p.strip() for p in rel_pathway_lines if p.strip()]

    return result


def main(limit=None):
    os.makedirs(DATA_DIR, exist_ok=True)
    pathways = fetch_list()
    if limit:
        pathways = pathways[:limit]
    print(f"Total: {len(pathways)} pathways")

    results = []
    for i, p in enumerate(pathways):
        print(f"  [{i+1}/{len(pathways)}] {p['id']}...", end=" ", flush=True)
        try:
            resp = requests.get(f"{BASE_URL}/get/{p['id']}", timeout=15)
            parsed = parse_kegg(resp.text)
            parsed["name"] = p["name"]
            results.append(parsed)
            print(f"desc={len(parsed['description'])}ch genes={len(parsed['genes'])}")
        except Exception as e:
            print(f"FAILED: {e}")
        time.sleep(0.3)

    out_path = os.path.join(DATA_DIR, "kegg_pathways.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(results)} pathways to {out_path}")

    total_desc = sum(len(r['description']) for r in results)
    total_genes = sum(len(r['genes']) for r in results)
    print(f"Avg description: {total_desc // len(results)} chars")
    print(f"Avg genes: {total_genes // len(results)}")
    print(f"Pathways with genes: {sum(1 for r in results if r['genes'])}")


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit=limit)
