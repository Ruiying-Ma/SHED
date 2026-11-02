"""Compare shed-tools against the outputs used in the SHED paper (SHTRAG repo, read-only).

    SHED_REGRESSION_DATA=/path/to/SHTRAG/data python tests/regression.py [--per-dataset N]

Checks, for sampled documents of each paper dataset:
  node_clustering  cluster(pdf, heading_identification) == stored node_clustering
  sht_skeleton     build_sht(...) == stored sht_skeleton (the SHED tree)
  greptext         per-doc entries of <dataset>_rand/toc_greptext_clean
  textspan         per-doc entries of <dataset>_rand/toc_textspan_clean
  numbered         per-doc lines of <dataset>_rand/toc_numbered_clean (not finance: it also
                   removes company names, which is dataset-specific and not ported)
and, for ETSI PDFs, that the bookmark backend reads exactly the stored `get_toc` outline.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

from shed_tools.builder import build_sht
from shed_tools.clustering import cluster
from shed_tools.layout.outline import read_outline
from shed_tools.toc import PAPER_PRESETS, section_own_texts, section_texts, toc_headings

RAND = {"civic": "civic_rand_v1", "contract": "contract_rand_v0_1",
        "finance": "finance_rand_v1", "qasper": "qasper_rand_v1"}
SKELETON = "sbert.gpt-4o-mini.c100.s100/sht_skeleton"


def data_root() -> Path:
    p = os.environ.get("SHED_REGRESSION_DATA")
    if not p:
        sys.exit("Set SHED_REGRESSION_DATA to SHTRAG's data/ directory")
    return Path(p)


def rand_index(root: Path, dataset: str):
    """base doc name -> (rand file name, 1-based doc index inside the merged file)."""
    queries = json.load(open(root / RAND[dataset] / "queries.json"))
    out = {}
    for q in queries:
        uniq = list(dict.fromkeys(q["new_file_names"]))  # merge used a dict keyed by doc
        for k, name in enumerate(uniq, start=1):
            out.setdefault(name, (q["file_name"], k))
    return out


def extract_doc(merged: dict, k: int) -> dict:
    prefix = f"1.{k}."
    return {key[len(prefix):]: v for key, v in merged.items() if key.startswith(prefix)}


def load_numbered(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if " | " in line:
            sid, h = line.split(" | ", 1)
            out[sid.strip()] = h
    return out


def strip_summaries(tree: dict) -> dict:
    """Paper skeletons are full SHTs with embeddings nulled, so head/list nodes still carry
    their LLM summary in texts[0]. Summaries are not part of the structure: blank them."""
    t = json.loads(json.dumps(tree))
    for n in t["nodes"]:
        if not n["is_dummy"] and n["type"] in ("head", "list"):
            n["texts"] = [""]
    return t


def drop_font_color(obj):
    """Font colors are reported slightly differently by older PyMuPDF releases (verified: SHTRAG's
    own code in this environment gives our values). Used only to label such diffs."""
    if isinstance(obj, dict):
        return {k: (None if k == "font_color" else drop_font_color(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [drop_font_color(x) for x in obj]
    return obj


def first_diff(a, b, path="") -> str:
    if type(a) != type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                return f"{path}/{k}: missing on {'ours' if k not in a else 'theirs'}"
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    return "" if a == b else f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}"


def _legacy_split_text_into_sentences(delimiters, text):
    """SHTRAG's Aug-2024 splitter (sht/utils.py @ e62bf86de). It dropped "sentences" that
    were only a delimiter (e.g. a lone "."). Trees first built before the Nov-2024 fix and
    later reloaded still carry this chunking."""
    import re
    regex_pattern = f"([{re.escape(''.join(delimiters))}])"
    split_parts = re.split(regex_pattern, text)
    sentences = [split_parts[i] + split_parts[i + 1] for i in range(0, len(split_parts) - 1, 2) if len(split_parts[i].strip()) > 0]
    if len(split_parts) % 2 != 0 and len(split_parts[-1].strip()) > 0:
        sentences.append(split_parts[-1])
    return sentences


def build_legacy(clusters):
    import shed_tools._text as T
    import shed_tools.builder as B
    orig = T.split_text_into_sentences
    T.split_text_into_sentences = B.split_text_into_sentences = _legacy_split_text_into_sentences
    try:
        return build_sht(clusters)
    finally:
        T.split_text_into_sentences = B.split_text_into_sentences = orig


def check_doc(root: Path, dataset: str, name: str, rindex: dict):
    """Yield (check, status, detail). status in {"pass", "fail", "skip"}."""
    base = root / dataset
    pdf = base / "pdf" / f"{name}.pdf"
    layout = json.load(open(base / "heading_identification" / f"{name}.json"))
    if isinstance(layout, str):
        layout = json.loads(layout)

    ours_clusters = cluster(str(pdf), layout)
    theirs_clusters = json.load(open(base / "node_clustering" / f"{name}.json"))
    d = first_diff(ours_clusters, theirs_clusters)
    if d and not first_diff(drop_font_color(ours_clusters), drop_font_color(theirs_clusters)):
        yield "node_clustering", "color-drift", d
    else:
        yield "node_clustering", ("fail" if d else "pass"), d

    tree = build_sht(ours_clusters)
    theirs_tree = strip_summaries(json.load(open(base / SKELETON / f"{name}.json")))
    d = first_diff(tree, theirs_tree)
    if d and not first_diff(drop_font_color(tree), drop_font_color(theirs_tree)):
        yield "sht_skeleton", "color-drift", d
    elif d:
        legacy = build_legacy(ours_clusters)
        if not first_diff(legacy, theirs_tree):
            # identical except for the old splitter: compare the TOC views on that tree
            yield "sht_skeleton", "legacy-pass", d
            tree = legacy
        else:
            yield "sht_skeleton", "fail", d
    else:
        yield "sht_skeleton", "pass", d

    opts = PAPER_PRESETS[dataset]
    if name not in rindex:
        for c in ("greptext", "textspan", "numbered"):
            yield c, "skip", "doc not used in the *_rand dataset"
        return
    rfile, k = rindex[name]
    rdir = root / RAND[dataset]
    nodes = tree["nodes"]

    for check, fname, ours in (
        ("greptext", "toc_greptext_clean", lambda: section_own_texts(nodes, opts)),
        ("textspan", "toc_textspan_clean", lambda: section_texts(nodes, opts)),
    ):
        p = rdir / fname / f"{rfile}.json"
        if not p.exists():
            yield check, "skip", f"{p} missing"
            continue
        theirs = extract_doc(json.load(open(p)), k)
        if not theirs:
            yield check, "skip", "doc has no TOC entries in the merged file"
            continue
        d = first_diff(ours(), theirs)
        yield check, ("fail" if d else "pass"), d

    if dataset == "finance":
        yield "numbered", "skip", "finance TOC also strips company names (not ported)"
    else:
        p = rdir / "toc_numbered_clean" / f"{rfile}.txt"
        theirs = extract_doc(load_numbered(p), k) if p.exists() else {}
        if not theirs:
            yield "numbered", "skip", "no entries"
        else:
            d = first_diff(toc_headings(nodes, opts), theirs)
            yield "numbered", ("fail" if d else "pass"), d


def sample_docs(root: Path, dataset: str, n: int, rindex: dict, seed: int = 0):
    names = sorted(p.stem for p in (root / dataset / SKELETON).glob("*.json"))
    names = [x for x in names if (root / dataset / "pdf" / f"{x}.pdf").exists()
             and (root / dataset / "heading_identification" / f"{x}.json").exists()]
    used = [x for x in names if x in rindex]
    rng = random.Random(seed)
    pool = used if len(used) >= n else names
    return sorted(rng.sample(pool, min(n, len(pool))))


def check_etsi(root: Path, n: int):
    d = root / "etsi"
    stems = sorted(p.stem for p in (d / "toc").glob("*.json"))[:n]
    for s in stems:
        ours = read_outline(str(d / "pdf" / f"{s}.pdf"))
        theirs = json.load(open(d / "toc" / f"{s}.json"))
        diff = first_diff(ours, theirs)
        yield s, ("fail" if diff else "pass"), diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=5)
    ap.add_argument("--datasets", nargs="*", default=list(RAND))
    ap.add_argument("--etsi", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = data_root()

    totals = defaultdict(lambda: defaultdict(int))
    failures = []
    for ds in args.datasets:
        rindex = rand_index(root, ds)
        for name in sample_docs(root, ds, args.per_dataset, rindex, args.seed):
            try:
                results = list(check_doc(root, ds, name, rindex))
            except Exception as e:  # report and continue
                results = [("error", "fail", f"{type(e).__name__}: {e}")]
            line = " ".join(f"{c}={s}" for c, s, _ in results)
            print(f"{ds:9s} {name[:45]:45s} {line}")
            for c, s, detail in results:
                totals[c][s] += 1
                if s == "fail":
                    failures.append((ds, name, c, detail))
    for stem, s, detail in check_etsi(root, args.etsi):
        print(f"{'etsi':9s} {stem[:45]:45s} outline={s}")
        totals["etsi_outline"][s] += 1
        if s == "fail":
            failures.append(("etsi", stem, "outline", detail))

    print("\nSummary:")
    for c, counts in totals.items():
        print(f"  {c:16s} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for ds, name, c, detail in failures:
        print(f"FAIL {ds}/{name} {c}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
