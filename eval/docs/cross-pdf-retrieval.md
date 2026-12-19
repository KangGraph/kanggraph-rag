# KAN-38 cross-PDF retrieval links

At question time `GraphRetriever` derives exact-normalised-name `kg:sameAs` links in memory
between entities of the selected same-owner document graphs only (the worker ask selects 1–5
documents; the evaluator uses the same retriever). The derivation reads `kg:normalizedName` and
`kg:ownerId` with the existing guarded `ENTITY_NAMES` query over only the selected named graphs
and documents. It uses no model call, writes nothing to the index, the stored `graph.ttl`, the
database, or the API/frontend contract.

- Match rule: identical stored `kg:normalizedName` on entities owned by the same owner, exactly
  as KAN-15's `semantic.link_same_as`; aliases and different normalised names never link.
- Scope: unselected graphs in the same in-memory store and foreign-owner graphs contribute
  nothing and raise nothing; existing `verify_scope` checks still refuse a selected graph whose
  document owner or document id does not match.
- Traversal: an entity follows its derived peers across documents. The derived peer is an
  identity alias within the hop layer: it does not add an extra hop, and page-to-mentioned-entity
  expansion plus page-level keyword seeding are enabled only when derived links exist. A
  single-document request therefore follows the previous retrieval path and returns the same
  evidence.
- Ranking weight: the ranking key inserts `cross_document * CROSS_DOCUMENT_PENALTY` (weight
  `1`, trace key `ranking_weights.cross_document`) after quality, hop and seed source order and
  before relation relevance. A derived link and every descendant reached through it carry
  `cross_document = true` and `cross_document_weight = 1` in `trace.ranked`; same-PDF nodes of
  equal earlier rank sort first and the node cap is never exceeded, so a cross-PDF neighbour
  cannot displace a stronger same-PDF match.
- Trace: each materialised derived link appears in `trace.derived_cross_pdf_steps` as
  `{entity, normalized_name, source_entity, source_document, target_document, derived: true, hop}`
  and in `trace.expansions` with `template: "derived_same_as"` and `derived: true`; the direct
  target also has `derived: true` in `trace.ranked`.

## Measured overhead

A deterministic synthetic fixture with five ~50-page PDF graphs (19,395 triples and 750 derived
entity rows) was queried 40 times without model calls: the link-free baseline median was 4.51
ms/ask, the feature active median was 15.90 ms/ask (+11.39 ms/ask), and deriving the links alone
was 1.67 ms median. Timings are workstation-specific.

## Departure from KAN-15

KAN-15 persists one directed `kg:sameAs` edge in the graph of the document added later, with its
own `kg:Evidence` node and `method: "exact-normalised-name"`; that stored edge is what KAN-17's
CQ4 checks. KAN-38 deliberately does not write or require stored links: it derives symmetric
same-name pairs across the selected documents in memory on every ask, stores no evidence node,
and marks the traversal as `derived` in the retrieval trace. The match rule stays KAN-15's exact
normalised name; only persistence and direction differ.
