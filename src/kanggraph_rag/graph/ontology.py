"""RDF terms of the KangGraph document structure graph (fixed by the KAN-7 spike).

``kg:`` is a placeholder namespace: the team must choose the final IRI before any permanent
production write, because every node IRI below moves with it.

``kg:Asset`` is the superclass of ``kg:TextBlock`` and the four visual/table classes. No
reasoner runs, so the builder writes the most specific class only and the subclass axioms are
documentation rather than data. ``kg:Evidence`` describes every extracted semantic edge; the
structural edges KAN-12 writes carry no provenance node.
"""

from __future__ import annotations

KG = "https://kanggraph.example/ns#"
DOCUMENT_BASE = "https://kanggraph.example/id/doc/"

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDF_TYPE = RDF + "type"
RDF_SUBJECT = RDF + "subject"
RDF_PREDICATE = RDF + "predicate"
RDF_OBJECT = RDF + "object"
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
ENTITY = KG + "Entity"

# KAN-12 emits these three structural predicates only; the six below them are extracted relations.
CONTAINS = KG + "contains"
REFERS_TO_FIGURE = KG + "refersToFigure"
REFERS_TO_TABLE = KG + "refersToTable"

# ``kg:sameAs``, never ``owl:sameAs``: a cross-document link carries a confidence, and
# ``owl:sameAs`` would invite a reasoner to fuse the two nodes into one.
MENTIONS = KG + "mentions"
DEPICTS = KG + "depicts"
EXPLAINS = KG + "explains"
CO_OCCURS_WITH = KG + "coOccursWith"
SAME_AS = KG + "sameAs"
EXTRACTED_PREDICATES = frozenset({MENTIONS, DEPICTS, EXPLAINS, CO_OCCURS_WITH, SAME_AS})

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

LABEL = KG + "label"
ALIAS = KG + "alias"
NORMALIZED_NAME = KG + "normalizedName"
CONFIDENCE = KG + "confidence"
METHOD = KG + "method"
MODEL_ID = KG + "modelId"
SNIPPET = KG + "snippet"
IN_DOCUMENT = KG + "inDocument"
ON_PAGE = KG + "onPage"
SOURCE = KG + "source"

# The inventory's asset type is already the most specific class, so no mapping is guessed.
ASSET_CLASSES = {
    "table": TABLE,
    "figure": FIGURE,
    "image": IMAGE,
    "diagram": DIAGRAM,
    "chart": CHART,
}
