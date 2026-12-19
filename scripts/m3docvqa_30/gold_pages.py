"""Find the PDF page of every evidence hop of the 30-question cross-PDF set.

usage: uv run python scripts/m3docvqa_30/gold_pages.py --pdfs eval/data/m3docvqa-30/pdfs \
           --mmqa eval/data/cache/multimodalqa --out gold_pages.json [--debug debug.json]

MultimodalQA says which passage, which table cell or which image answers each hop, but not which PDF
page holds it. This script finds that page by matching the source passage or table row against the
text of each PDF page (poppler's ``pdftotext``, independent of the pipeline's parser), and finds
the page of an image from the pictures ``pdfimages`` lists. Needs poppler-utils and the files
``MMQA_dev``, ``MMQA_texts``, ``MMQA_tables`` and ``MMQA_images`` (``.jsonl.gz``) from the
MultimodalQA commit pinned in build.py.

Each evidence item has a role. ``intermediate`` holds the answer of the inner question, ``answer``
holds the final answer, and ``support`` is a document the question needs but neither answer sits in.
The committed output holds only identifiers, page numbers and the match quality. It holds no
question, answer or page text. Page numbers are valid only for the PDFs whose SHA-256 is recorded.
"""

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_IMAGE_SIDE = 80  # smaller pictures are icons, not evidence
SHINGLE = 4
TEXT_MARGIN = 0.15  # a page within this of the best passage match also holds part of the passage
TABLE_WINDOW = 400  # characters around the anchor cell in which the other cells must appear


# Where matching picks a page that a reader would not use as evidence, the page was read and set by
# hand. Each entry says why. ``(sample id, document)`` -> (page, reason).
OVERRIDES: dict[tuple[str, str], tuple[int, str]] = {
    (
        "mmqa-19",
        "List_of_One_Day_International_cricket_records",
    ): (19, "the 'Fastest centuries' table; the passage's summary sentence is not in this render"),
    (
        "mmqa-30",
        "Shorty_Awards",
    ): (2, "the ceremonies table; page 4 only describes the 9th ceremony in prose"),
    (
        "mmqa-14",
        "Whitney_film",
    ): (
        1,
        "the pinned revision is a disambiguation page; its line on the 2015 film names the actress",
    ),
}


# Matches that were weaker than exact and then confirmed by reading the page or looking at it.
CHECKED: dict[tuple[str, str], str] = {
    ("mmqa-06", "Mass_Effect_3"): "page 1 shows the game cover in the infobox",
    ("mmqa-16", "The_Fosters_2013_TV_series"): "page 1 shows the show's infobox picture",
    ("mmqa-29", "Shaun_of_the_Dead"): "page 1 shows the film poster in the infobox",
    ("mmqa-30", "PlayStation_Theater"): "page 1 shows the photo of the venue",
    ("mmqa-07", "Harry_Potter_and_the_Prisoner_of_Azkaban_film"): "page 1 names the next film",
    ("mmqa-09", "Communist_Party_of_India"): "page 1 lead gives the founding date",
    ("mmqa-15", "Ali_Daei"): "page 1 lead gives the birth date",
    ("mmqa-26", "Mike_Einziger"): "page 1 says he co-wrote the song; page 3 repeats it",
}


def norm(text: str) -> str:
    """Lower-case words only, so citation marks like [12] and layout do not break a match."""
    text = re.sub(r"\[[^\[\]]{1,20}\]", " ", unicodedata.normalize("NFKC", text))
    return " ".join(re.sub(r"[\W_]+", " ", text.casefold()).split())


def shingles(text: str, size: int = SHINGLE) -> set[tuple[str, ...]]:
    words = norm(text).split()
    return {tuple(words[i : i + size]) for i in range(max(0, len(words) - size + 1))}


def document_name(title: str) -> str:
    """The PDF name the builder gives a Wikipedia article title."""
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")


def pdf_pages(pdf: Path, layout: bool) -> list[str]:
    command = ["pdftotext", *(["-layout"] if layout else []), str(pdf), "-"]
    text = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    pages = text.split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def content_image_pages(pdf: Path) -> list[int]:
    """Pages that carry a picture large enough to be evidence, in page order."""
    listing = subprocess.run(
        ["pdfimages", "-list", str(pdf)], capture_output=True, text=True, check=True
    ).stdout.splitlines()[2:]
    pages: set[int] = set()
    for line in listing:
        fields = line.split()
        if len(fields) > 4 and fields[2] == "image":
            if min(int(fields[3]), int(fields[4])) >= MIN_IMAGE_SIDE:
                pages.add(int(fields[0]))
    return sorted(pages)


def read_rows(path: Path, wanted: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            key = row.get("qid", row.get("id"))
            if key in wanted:
                found[key] = row
    return found


def grade(score: float) -> str:
    return "exact" if score >= 0.8 else "probable" if score >= 0.5 else "weak"


def locate_passage(pages: list[str], passage: str, start_byte: int | None, answer: str | None):
    """Pages that hold a passage.

    When the answer's position is known, the page is the one where the answer sits among the same
    neighbouring words. The page text was rewritten after the passage was quoted, so whole sentences
    rarely match, but a few words around the answer do. Otherwise the page is the one that holds
    most of the passage's rare words.
    """
    texts = [norm(page) for page in pages]
    if start_byte is not None and answer is not None and norm(answer):
        index = len(passage.encode("utf-8")[:start_byte].decode("utf-8", errors="ignore"))
        around = norm(passage[max(0, index - 120) : index]).split()[-8:]
        around += norm(passage[index + len(answer) : index + len(answer) + 120]).split()[:8]
        target = re.escape(norm(answer))
        scores = []
        for text in texts:
            best = 0.0
            for match in re.finditer(rf"(?<!\w){target}(?!\w)", text):
                window = set(text[max(0, match.start() - 200) : match.end() + 200].split())
                best = max(
                    best, sum(word in window for word in around) / len(around) if around else 1
                )
            scores.append(best)
        top = max(scores, default=0.0)
        if top >= 0.5:
            holders = [n for n, score in enumerate(scores, 1) if score >= top - TEXT_MARGIN]
            return holders, scores.index(top) + 1, grade(top), "answer in context", round(top, 2)
    word_sets = [set(text.split()) for text in texts]
    frequency: dict[str, int] = defaultdict(int)
    for words in word_sets:
        for word in words:
            frequency[word] += 1
    rare = {word for word in set(norm(passage).split()) if len(word) >= 4 and frequency[word] <= 3}
    if len(rare) < 5:
        return [], None, "weak", "too few rare words", 0.0
    scores = [len(rare & words) / len(rare) for words in word_sets]
    top = max(scores)
    holders = [n for n, score in enumerate(scores, 1) if score >= max(0.3, top - TEXT_MARGIN)]
    primary = scores.index(top) + 1 if top >= 0.3 else None
    return holders, primary, grade(top), "rare words of the passage", round(top, 2)


def locate_row(variants: list[list[str]], cells: list[str], neighbours: list[list[str]] = ()):
    """Pages that hold a table row: its cells must sit close together around its rarest cell.

    Cells that appear nowhere in the PDF (a footnote link, a name spelled differently now) are left
    out of the score. They are counted in ``coverage`` so a row built from few cells shows as weak.
    When several pages hold the row, the one that also holds the rows above and below it wins.
    """
    useful = [norm(cell) for cell in cells if len(norm(cell)) >= 3 and "http" not in cell]
    texts = [norm(page) for pages in variants for page in pages]
    present = [cell for cell in useful if any(cell in text for text in texts)]
    if not present:
        return [], None, "weak", "row not found", 0.0
    anchor = min(present, key=lambda cell: (sum(text.count(cell) for text in texts), -len(cell)))
    scores: dict[int, float] = defaultdict(float)
    around: dict[int, float] = defaultdict(float)
    for pages in variants:
        for number, page in enumerate(pages, 1):
            text = norm(page)
            for match in re.finditer(re.escape(anchor), text):
                window = text[max(0, match.start() - TABLE_WINDOW) : match.end() + TABLE_WINDOW]
                score = sum(cell in window for cell in present) / len(present)
                scores[number] = max(scores[number], score)
                if score >= scores[number]:
                    wide = text[
                        max(0, match.start() - 4 * TABLE_WINDOW) : match.end() + 4 * TABLE_WINDOW
                    ]
                    seen = [
                        sum(cell in wide for cell in cells_) / len(cells_)
                        for cells_ in (
                            [norm(c) for c in row if len(norm(c)) >= 3] for row in neighbours
                        )
                        if cells_
                    ]
                    around[number] = max(around[number], sum(seen) / len(seen) if seen else 0.0)
    best = max(scores.values())
    holders = [n for n, score in sorted(scores.items()) if score >= best - 1e-9]
    method = "table row"
    if len(holders) > 1 and neighbours:
        top = max(around[n] for n in holders)
        narrowed = [n for n in holders if around[n] >= top - 1e-9]
        if len(narrowed) < len(holders):
            holders, method = narrowed, "table row and its neighbours"
    coverage = len(present) / len(useful)
    score = best * coverage
    confidence = (
        "exact"
        if best >= 0.99 and coverage >= 0.6 and len(holders) == 1
        else ("ambiguous" if best >= 0.99 and coverage >= 0.6 else grade(score))
    )
    return holders, holders[0], confidence, method, round(score, 2)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotate(pdf_dir: Path, mmqa_dir: Path) -> tuple[dict, dict]:
    selection = json.loads((HERE / "selection.json").read_text())
    picked = {item["qid"]: item for item in selection["questions"]}
    questions = read_rows(mmqa_dir / "MMQA_dev.jsonl.gz", set(picked))
    needed: dict[str, set[str]] = {"text": set(), "table": set(), "image": set()}
    for row in questions.values():
        for part in row["supporting_context"]:
            needed[part["doc_part"]].add(part["doc_id"])
    docs = {
        part: read_rows(mmqa_dir / f"MMQA_{part}s.jsonl.gz", ids) for part, ids in needed.items()
    }

    cache: dict[str, dict] = {}

    def pdf(name: str) -> dict:
        if name not in cache:
            path = pdf_dir / f"{name}.pdf"
            cache[name] = {
                "path": path,
                "plain": pdf_pages(path, layout=False),
                "layout": pdf_pages(path, layout=True),
                "images": content_image_pages(path),
            }
        return cache[name]

    output: dict[str, dict] = {}
    debug: dict[str, dict] = {}
    for qid, item in picked.items():
        row = questions[qid]
        answers = row["answers"]
        inner = [part for group in row["metadata"]["intermediate_answers"] for part in group]
        roles: dict[str, set[str]] = defaultdict(set)
        cells: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
        starts: dict[tuple[str, str], tuple[int, str]] = {}
        for role, parts in (("answer", answers), ("intermediate", inner)):
            for part in parts:
                for instance in part.get("text_instances", []):
                    roles[instance["doc_id"]].add(role)
                    starts[(role, instance["doc_id"])] = (instance["start_byte"], instance["text"])
                for instance in part.get("image_instances", []):
                    roles[instance["doc_id"]].add(role)
                for index in part.get("table_indices", []):
                    table_id = row["metadata"]["table_id"]
                    roles[table_id].add(role)
                    cells[table_id].append((role, index))
        entries = []
        for support in row["supporting_context"]:
            doc_id, part = support["doc_id"], support["doc_part"]
            record = docs[part][doc_id]
            name = document_name(record["title"])
            if name not in item["gold_documents"]:
                raise SystemExit(f"{item['sample_id']}: {name} is not one of the gold documents")
            data = pdf(name)
            found_roles = sorted(roles.get(doc_id) or {"support"})
            base = {"modality": part, "document_id": name, "roles": found_roles}
            note = {"title": record["title"]}
            if part == "text":
                start = next(
                    (
                        starts[(r, doc_id)]
                        for r in ("answer", "intermediate")
                        if (r, doc_id) in starts
                    ),
                    (None, None),
                )
                holders, primary, confidence, method, score = locate_passage(
                    data["plain"], record["text"], start[0], start[1]
                )
            elif part == "table":
                table = record["table"]
                wanted = cells.get(doc_id) or []
                holders, primary, confidence, method, score = [], None, "weak", "no row index", 0.0
                for _role, (row_index, _col) in wanted:
                    table_rows = table["table_rows"]
                    cell_texts = [cell["text"] for cell in table_rows[row_index]]
                    nearby = [
                        [cell["text"] for cell in table_rows[other]]
                        for other in (row_index - 1, row_index + 1)
                        if 0 <= other < len(table_rows)
                    ]
                    holders, primary, confidence, method, score = locate_row(
                        [data["plain"], data["layout"]], cell_texts, nearby
                    )
                    note.setdefault("rows", []).append(row_index)
                if not wanted:
                    first = [cell["text"] for cell in table["table_rows"][0]]
                    holders, primary, confidence, method, score = locate_row(
                        [data["plain"], data["layout"]], first
                    )
                    method = "first row of the table"
                    confidence = "table-level" if holders else "weak"
            else:
                holders = data["images"]
                primary = holders[0] if holders else None
                confidence = "exact" if len(holders) == 1 else "probable" if holders else "weak"
                method = "the only picture page" if len(holders) == 1 else "first picture page"
                score = 1.0 if holders else 0.0
            if (item["sample_id"], name) in CHECKED and confidence != "exact":
                confidence, method = (
                    "checked",
                    f"{method}; checked: {CHECKED[(item['sample_id'], name)]}",
                )
            override = OVERRIDES.get((item["sample_id"], name))
            if override:
                primary, method, confidence, score = (
                    override[0],
                    f"manual: {override[1]}",
                    "manual",
                    1.0,
                )
                holders = [primary]
            entries.append(
                {
                    **base,
                    "pages": [primary] if part == "image" and primary else holders,
                    "primary_page": primary,
                    "candidate_pages": holders,
                    "confidence": confidence,
                    "method": method,
                    "score": score,
                }
            )
            debug.setdefault(item["sample_id"], {})[doc_id[:8]] = note
        hops: dict[str, list[list]] = {"1": [], "2": []}
        for entry in entries:
            for role, hop in (("intermediate", "1"), ("answer", "2")):
                if role in entry["roles"] and entry["primary_page"]:
                    pair = [entry["document_id"], entry["primary_page"]]
                    if pair not in hops[hop]:
                        hops[hop].append(pair)
        output[item["sample_id"]] = {
            "qid": qid,
            "type": row["metadata"]["type"],
            "hops": hops,
            "items": entries,
            "gold_pages": sorted(
                {
                    (entry["document_id"], entry["primary_page"])
                    for entry in entries
                    if entry["primary_page"] and entry["roles"] != ["support"]
                }
            ),
        }
    for sample in output.values():
        sample["gold_pages"] = [list(pair) for pair in sample["gold_pages"]]
    hashes = {name: sha256(data["path"]) for name, data in cache.items()}
    return {"pdf_sha256": dict(sorted(hashes.items())), "questions": output}, debug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdfs", type=Path, required=True, help="folder with the 64 PDFs")
    parser.add_argument("--mmqa", type=Path, required=True, help="folder with the MMQA_*.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--debug", type=Path, help="write titles and rows, never committed")
    args = parser.parse_args()
    result, debug = annotate(args.pdfs, args.mmqa)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    if args.debug:
        args.debug.write_text(json.dumps(debug, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out}: {len(result['questions'])} questions")


if __name__ == "__main__":
    main()
