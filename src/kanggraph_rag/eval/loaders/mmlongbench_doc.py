"""Pinned official GitHub annotations and PDFs; no inference or annotation repair."""

import ast
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import httpx
from pypdf import PdfReader

from kanggraph_rag.eval.io import digest, file_hash, inside, read_json
from kanggraph_rag.eval.schemas import Dataset, Document, Page, Sample

REVISION = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
ANNOTATIONS_SHA256 = "4ffadad60b18cd7ede864155f3e8a366fe4deec2189b3d0a25691b7df4b839e8"
BASE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{REVISION}"
LABELS = {
    "Pure-text (Plain-text)": "text",
    "Table": "table",
    "Chart": "chart",
    "Figure": "image",
    "Generalized-text (Layout)": "layout",
}
KINDS = {
    "Int": "integer",
    "Float": "float",
    "Str": "string",
    "List": "list",
    "None": "unanswerable",
}


def literal_list(value):
    result = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(result, list):
        raise ValueError("expected a literal list")
    return result


def download(url: str, path: Path, expected: str | None = None):
    if path.exists():
        if expected and file_hash(path) != expected:
            raise ValueError(f"checksum mismatch in cached file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    try:
        transport = httpx.HTTPTransport(retries=2)
        with httpx.Client(transport=transport, follow_redirects=True, timeout=90) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for chunk in response.iter_bytes():
                        stream.write(chunk)
        if expected and file_hash(tmp) != expected:
            raise ValueError(f"download checksum mismatch: {url}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class MMLongBenchDocLoader:
    def __init__(self, options: dict, root: Path):
        self.root = root
        self.options = options
        self.revision = options.get("revision", REVISION)
        if self.revision != REVISION:
            raise ValueError("unsupported revision; pin and audit a new loader snapshot explicitly")
        self.cache = inside(root, options.get("cache_dir", "data/cache/mmlongbench-doc"))
        self.docs: dict[str, Document] = {}
        self.rows = []

    def load(self) -> Dataset:
        source = self.options.get("source_path")
        path = inside(self.root, source) if source else self.cache / "samples.json"
        if source:
            if file_hash(path) != ANNOTATIONS_SHA256:
                raise ValueError("local annotation checksum does not match the pinned snapshot")
        else:
            download(BASE + "/data/samples.json", path, ANNOTATIONS_SHA256)
        self.rows = read_json(path)
        for name in sorted({r["doc_id"] for r in self.rows}):
            location = inside(self.cache / "documents", name)
            self.docs[name] = Document(
                document_id=name,
                pdf_path=location.relative_to(self.root).as_posix(),
                source_uri=BASE + "/data/documents/" + quote(name, safe="/"),
                source_revision=self.revision,
            )
        return self._dataset()

    def _dataset(self) -> Dataset:
        samples = []
        seen = set()
        for index, row in enumerate(self.rows):
            issues = []
            duplicate = (row["doc_id"], row["question"]) in seen
            seen.add((row["doc_id"], row["question"]))
            if duplicate:
                issues.append("duplicate_document_question_pair")
            try:
                pages = literal_list(row["evidence_pages"])
            except (ValueError, SyntaxError):
                pages = []
                issues.append("malformed_evidence_pages")
            try:
                sources = literal_list(row["evidence_sources"])
            except (ValueError, SyntaxError):
                sources = []
                issues.append("malformed_evidence_types")
            if any(not isinstance(s, str) or s not in LABELS for s in sources):
                issues.append("unknown_evidence_type")
            types = sorted({LABELS[s] for s in sources if isinstance(s, str) and s in LABELS})
            if not types:
                issues.append("missing_evidence_types")
            doc = self.docs[row["doc_id"]]
            invalid = any(
                type(p) is not int or p < 1 or (doc.page_count is not None and p > doc.page_count)
                for p in pages
            )
            invalid |= "malformed_evidence_pages" in issues
            if invalid:
                issues.append("invalid_evidence_pages")
            usable = sorted(
                {
                    p
                    for p in pages
                    if type(p) is int and p > 0 and (doc.page_count is None or p <= doc.page_count)
                }
            )
            unanswerable = row["answer"] == "Not answerable"
            kind = KINDS[row["answer_format"]]
            if unanswerable != (kind == "unanswerable"):
                raise ValueError(f"answer format conflict in source row {index}")
            if unanswerable and (pages or sources):
                issues.append("unanswerable_with_evidence")
            status = (
                "not_applicable"
                if unanswerable
                else "invalid"
                if invalid
                else "valid"
                if usable
                else "missing"
            )
            scope = (
                "unanswerable"
                if unanswerable
                else "unknown"
                if status != "valid"
                else "single"
                if len(usable) == 1
                else "cross"
            )
            answer = row["answer"]
            if kind == "list":
                if isinstance(answer, str) and answer.startswith("["):
                    answer = literal_list(answer)
                elif not isinstance(answer, list):
                    # Upstream treats scalar references labelled List as one-item lists.
                    answer = [answer]
                    issues.append("list_answer_scalar_wrapped")
            samples.append(
                Sample(
                    sample_id=f"mmlongbench-doc:{self.revision[:12]}:{index:04d}:{digest(row)[:12]}",
                    dataset_id="mmlongbench-doc",
                    dataset_revision=self.revision,
                    source_row_id=str(index),
                    document_ids=[doc.document_id],
                    question=row["question"],
                    reference_answer=answer,
                    answer_kind=kind,
                    is_unanswerable=unanswerable,
                    gold_pages=[Page(document_id=doc.document_id, page_number=p) for p in usable],
                    evidence_types=types,
                    evidence_status=status,
                    page_scope=scope,
                    raw_metadata=row,
                    validation_issues=issues,
                )
            )
        return Dataset(
            dataset_id="mmlongbench-doc",
            revision=self.revision,
            source_sha256=ANNOTATIONS_SHA256,
            documents=list(self.docs.values()),
            samples=samples,
        )

    def materialize(self, document_ids: list[str]) -> Dataset:
        # Pin PDFs to Git blob IDs, then record portable SHA-256 hashes in the manifest.
        tree_path = self.cache / "tree.json"
        download(
            f"https://api.github.com/repos/mayubo2333/MMLongBench-Doc/git/trees/{REVISION}?recursive=1",
            tree_path,
        )
        entries = {x["path"]: x for x in read_json(tree_path)["tree"]}

        def fetch(name):
            document = self.docs[name]
            path = inside(self.root, document.pdf_path)
            download(document.source_uri, path)
            data = path.read_bytes()
            git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if git_hash != entries[f"data/documents/{name}"]["sha"]:
                raise ValueError(f"PDF does not match pinned Git blob: {name}")
            count = len(PdfReader(path).pages)
            return document.model_copy(update={"sha256": file_hash(path), "page_count": count})

        with ThreadPoolExecutor(max_workers=4) as pool:
            for document in pool.map(fetch, sorted(document_ids)):
                self.docs[document.document_id] = document
        return self._dataset()
