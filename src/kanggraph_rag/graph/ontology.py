"""RDF terms of the KangGraph document structure graph (fixed by the KAN-7 spike).

``kg:`` is a placeholder namespace: the team must choose the final IRI before any permanent
production write, because every node IRI below moves with it.

``kg:Asset`` is the superclass of ``kg:TextBlock`` and the four visual/table classes. No
reasoner runs, so the builder writes the most specific class only and the subclass axioms are
documentation rather than data. ``kg:Evidence`` exists for the provenance nodes KAN-15 adds
beside extracted edges; this layer writes none.
"""

from __future__ import annotations

KG = "https://kanggraph.example/ns#"
DOCUMENT_BASE = "https://kanggraph.example/id/doc/"

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
XSD_INTEGER = "http://www.w3.org/2001/XMLSchema#integer"
XSD_DECIMAL = "http://www.w3.org/2001/XMLSchema#decimal"

DOCUMENT = KG + "Document"
SECTION = KG + "Section"
PAGE = KG + "Page"
ASSET = KG + "Asset"
TEXT_BLOCK = KG + "TextBlock"
TABLE = KG + "Table"
FIGURE = KG + "Figure"
IMAGE = KG + "Image"
DIAGRAM = KG + "Diagram"
CHART = KG + "Chart"
EVIDENCE = KG + "Evidence"

# KAN-12 emits these three predicates only; depicts/explains/coOccursWith/sameAs are KAN-15.
CONTAINS = KG + "contains"
REFERS_TO_FIGURE = KG + "refersToFigure"
REFERS_TO_TABLE = KG + "refersToTable"

DOC_ID = KG + "docId"
SHA256 = KG + "sha256"
FILENAME = KG + "filename"
NUM_PAGES = KG + "numPages"
PARSER = KG + "parser"
OWNER_ID = KG + "ownerId"
PAGE_NUMBER = KG + "pageNumber"
PAGE_WIDTH = KG + "pageWidth"
PAGE_HEIGHT = KG + "pageHeight"
TITLE = KG + "title"
LEVEL = KG + "level"
BLOCK_ID = KG + "blockId"
BLOCK_KIND = KG + "blockKind"
TEXT = KG + "text"
READING_ORDER = KG + "readingOrder"
CHUNK_ID = KG + "chunkId"
ASSET_ID = KG + "assetId"
SOURCE_CAPTION = KG + "sourceCaption"
BBOX_X0 = KG + "bboxX0"
BBOX_Y0 = KG + "bboxY0"
BBOX_X1 = KG + "bboxX1"
BBOX_Y1 = KG + "bboxY1"
OBJECT_KEY = KG + "objectKey"

# The inventory's asset type is already the most specific class, so no mapping is guessed.
ASSET_CLASSES = {
    "table": TABLE,
    "figure": FIGURE,
    "image": IMAGE,
    "diagram": DIAGRAM,
    "chart": CHART,
}
