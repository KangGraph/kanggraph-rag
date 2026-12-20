from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import pyoxigraph
import rdflib

from .build import (
    asset_iri,
    block_iri,
    build_document_graph,
    doc_iri,
    entity_iri,
    graph_iri,
    section_iri,
)
from .synthetic import synthetic_document

SPIKE_DIR = Path(__file__).resolve().parent.parent
STORES = ["rdflib", "oxigraph"]


def iri(value: str) -> dict:
    return {"iri": str(value)}


def lit(value: object) -> dict:
    return {"lit": value}


def write_corpus(n_docs: int, pages: int, mentions: int, out_dir: Path):
    """Write ``n_docs`` Turtle files. Each document after the first links to the one before."""
    rng = random.Random(7)
    files, docs = [], []
    for i in range(n_docs):
        link_to = (docs[-1][0].doc_id, set(docs[-1][1].entities)) if docs else None
        inventory, semantic = synthetic_document(i, pages, 120, rng, link_to, mentions)
        path = out_dir / f"{inventory.doc_id}-m{mentions}.ttl"
        build_document_graph(inventory, semantic).serialize(path, format="turtle")
        files.append((str(graph_iri(inventory.doc_id)), str(path)))
        docs.append((inventory, semantic))
    return files, docs


def _depicted(semantic) -> list[str]:
    return [c.object.split(":", 1)[1] for c in semantic.claims if c.predicate == "depicts"]


def single_doc_runs(files, docs) -> list[dict]:
    graph = [files[0][0]]
    d = docs[0][0].doc_id
    concept = iri(entity_iri(d, _depicted(docs[0][1])[0]))
    section = {"section": iri(section_iri(d, 1))}
    return [
        {"query": "assets_on_page", "graphs": graph,
         "params": {"doc": iri(doc_iri(d)), "pageNumber": lit(2)}},
        {"query": "text_referring_to", "graphs": graph,
         "params": {"doc": iri(doc_iri(d)), "label": lit("Figure 1")}},
        {"query": "section_items", "graphs": graph, "params": section},
        {"query": "section_items", "graphs": graph, "params": section, "style": "native",
         "label": "section_items (native binding)"},
        {"query": "section_trail", "graphs": graph,
         "params": {"item": iri(asset_iri(d, "asset-0001"))}},
        {"query": "evidence_for", "graphs": graph,
         "params": {"s": iri(block_iri(d, "p2-7")), "o": iri(asset_iri(d, "asset-0001"))}},
        {"query": "depicts_or_explains", "graphs": graph, "params": {"concept": concept}},
        {"query": "co_occurring", "graphs": graph, "params": {"concept": concept}},
    ]  # fmt: skip


def cross_doc_runs(files, docs, query: str) -> list[dict]:
    """CQ4 from the second document, starting at a linked entity whose counterpart in the
    first document is depicted, so the bounded query has an answer to find."""
    first_sem, (later, later_sem) = docs[0][1], docs[1]
    mentioned = {c.object.split(":", 1)[1] for c in later_sem.claims if c.predicate == "mentions"}
    depicted = set(_depicted(first_sem))
    links = [s for s in later_sem.same_as if s.slug in mentioned]
    link = next((s for s in links if s.other_slug in depicted), links[0])
    return [
        {
            "query": query,
            "graphs": [graph for graph, _ in files],
            "params": {
                "concept": iri(entity_iri(later.doc_id, link.slug)),
                "minConfidence": lit(0.5),
            },
        }
    ]


def probe(store: str, files, runs, repeats: int, timeout_s: float) -> dict:
    spec = {"store": store, "files": files, "runs": runs, "repeats": repeats}
    try:
        done = subprocess.run(
            [sys.executable, "-m", "k1.probe"],
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=SPIKE_DIR,
            check=True,
        )
    except subprocess.TimeoutExpired:
        return {"timeout_s": timeout_s}
    return json.loads(done.stdout)


def cell(result: dict, query: str) -> str:
    if "timeout_s" in result:
        return f"over {result['timeout_s']:g} s (stopped)"
    r = result["queries"][query]
    return f"{r['median_ms']:.1f} ms ({r['rows']} rows)"


def to_markdown(report: dict) -> str:
    lines = [
        f"Machine: {report['machine']}. Python {report['python']}, rdflib {report['rdflib']}, "
        f"pyoxigraph {report['pyoxigraph']}. Each cell is a separate process. Query times are "
        f"the median of {report['repeats']} runs. RSS is the process high-water mark.",
        "",
        "### One 28-page document",
        "",
    ]
    for single in report["single"]:
        res = single["stores"]
        lines += [
            f"#### {single['mentions']} entities per text block: {single['triples']:,} triples, "
            f"{single['turtle_kib']:,} KiB Turtle",
            "",
            "| measure | " + " | ".join(STORES) + " |",
            "|---|" + "---|" * len(STORES),
            "| load Turtle file (ms) | "
            + " | ".join(f"{res[s]['load_s'] * 1000:.0f}" for s in STORES)
            + " |",
            "| RSS before load (MiB) | "
            + " | ".join(f"{res[s]['rss_before_load_mib']:.1f}" for s in STORES)
            + " |",
            "| RSS peak (MiB) | "
            + " | ".join(f"{res[s]['rss_peak_mib']:.1f}" for s in STORES)
            + " |",
            "| RSS added by the graph (MiB) | "
            + " | ".join(
                f"{res[s]['rss_peak_mib'] - res[s]['rss_before_load_mib']:.1f}" for s in STORES
            )
            + " |",
        ]
        for query in res[STORES[0]]["queries"]:
            lines.append(f"| {query} | " + " | ".join(cell(res[s], query) for s in STORES) + " |")
        lines.append("")
    lines += ["### CQ4 across documents of one user", ""]
    lines += [
        "| documents | triples | store | load (ms) | RSS peak (MiB) | bounded, at most 3 hops "
        "| unbounded kg:coOccursWith* |",
        "|---|---|---|---|---|---|---|",
    ]
    for cross in report["cross"]:
        triples = cross["bounded"]["oxigraph"].get("triples")
        for s in STORES:
            b, u = cross["bounded"][s], cross["unbounded"][s]
            if "timeout_s" in b:
                load = rss = "not reached"
            else:
                load, rss = f"{b['load_s'] * 1000:.0f}", f"{b['rss_peak_mib']:.1f}"
            lines.append(
                f"| {cross['docs']} | {triples:,} | {s} | {load} | {rss} "
                f"| {cell(b, 'cross_doc_path')} | {cell(u, 'cross_doc_unbounded')} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Time and measure rdflib and Oxigraph.")
    parser.add_argument("--pages", type=int, default=28)
    parser.add_argument("--mentions", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--docs", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=SPIKE_DIR / "results")
    parser.add_argument(
        "--render", action="store_true", help="only rewrite bench.md from bench.json"
    )
    args = parser.parse_args()
    if args.render:
        report = json.loads((args.out / "bench.json").read_text())
        (args.out / "bench.md").write_text(to_markdown(report))
        print(to_markdown(report))
        return

    report = {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "rdflib": rdflib.__version__,
        "pyoxigraph": pyoxigraph.__version__,
        "repeats": args.repeats,
        "pages": args.pages,
        "single": [],
        "cross": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for mentions in args.mentions:
            files, docs = write_corpus(1, args.pages, mentions, Path(tmp))
            runs = single_doc_runs(files, docs)
            stores = {s: probe(s, files, runs, args.repeats, args.timeout_s) for s in STORES}
            report["single"].append(
                {
                    "mentions": mentions,
                    "triples": stores["oxigraph"]["triples"],
                    "turtle_kib": Path(files[0][1]).stat().st_size // 1024,
                    "stores": stores,
                }
            )
            print(f"single doc, {mentions} mentions per block: done", flush=True)
        for n_docs in args.docs:
            files, docs = write_corpus(n_docs, args.pages, 2, Path(tmp))
            entry = {"docs": n_docs, "bounded": {}, "unbounded": {}}
            for s in STORES:
                entry["bounded"][s] = probe(
                    s, files, cross_doc_runs(files, docs, "cross_doc_path"), args.repeats,
                    args.timeout_s,
                )  # fmt: skip
                entry["unbounded"][s] = probe(
                    s, files, cross_doc_runs(files, docs, "cross_doc_unbounded"), 1,
                    args.timeout_s,
                )  # fmt: skip
            report["cross"].append(entry)
            print(f"{n_docs} documents: done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "bench.md").write_text(to_markdown(report))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
