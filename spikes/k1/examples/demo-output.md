Store: oxigraph, 536 triples in 2 named graphs, loaded from the Turtle files in examples/.

### assets_on_page

Which text blocks and assets are on page N of a document, in reading order? (K2)

| doc | pageNumber | order | item | type | label |
|---|---|---|---|---|---|
| a1b2c3d4e5f6 | 1 | 0 | a1b2c3d4e5f6/block/p1-0 | kg:TextBlock |  |
| a1b2c3d4e5f6 | 1 | 1 | a1b2c3d4e5f6/block/p1-1 | kg:TextBlock |  |
| a1b2c3d4e5f6 | 1 | 2 | a1b2c3d4e5f6/block/p1-2 | kg:TextBlock |  |
| a1b2c3d4e5f6 | 1 | 3 | a1b2c3d4e5f6/asset/asset-0001 | kg:Diagram | Figure 1 |
| a1b2c3d4e5f6 | 1 | 4 | a1b2c3d4e5f6/block/p1-4 | kg:TextBlock |  |

### text_referring_to

Which text blocks refer to Figure N or Table N? (K2)

| doc | label | block | pageNumber | text |
|---|---|---|---|---|
| a1b2c3d4e5f6 | Figure 2 | a1b2c3d4e5f6/block/p2-1 | 2 | As Figure 2 shows, efficiency falls about 0.4% per degree. |

### section_items

Which blocks and assets sit under a section, subsections included? (kg:contains+)

| section | item | type |
|---|---|---|
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/asset/asset-0002 | kg:Chart |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/asset/asset-0003 | kg:Table |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/block/p2-0 | kg:TextBlock |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/block/p2-1 | kg:TextBlock |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/block/p3-0 | kg:TextBlock |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/block/p3-1 | kg:TextBlock |
| a1b2c3d4e5f6/section/2 | a1b2c3d4e5f6/block/p3-2 | kg:TextBlock |

### section_trail

Which sections hold an item, outermost first? (inverse kg:contains+)

| item | level | title |
|---|---|---|
| a1b2c3d4e5f6/asset/asset-0003 | 1 | 2 Results |
| a1b2c3d4e5f6/asset/asset-0003 | 2 | 2.1 Seasonal comparison |

### depicts_or_explains

CQ1: Which assets depict or explain an entity, or the same entity in another of the user's documents, with page and provenance?

| concept | filename | pageNumber | asset | edge | method | confidence |
|---|---|---|---|---|---|---|
| a1b2c3d4e5f6/entity/efficiency | battery-report.pdf | 2 | f6e5d4c3b2a1/asset/asset-0001 | depicts | llm-extraction | 0.9 |
| a1b2c3d4e5f6/entity/efficiency | solar-study.pdf | 2 | a1b2c3d4e5f6/asset/asset-0002 | depicts | llm-extraction | 0.92 |

### co_occurring

CQ3: Which entities appear together with an entity, in text and in visuals?

| concept | filename | other | modality |
|---|---|---|---|
| a1b2c3d4e5f6/entity/efficiency | battery-report.pdf | battery | text |
| a1b2c3d4e5f6/entity/efficiency | battery-report.pdf | battery | visual |
| a1b2c3d4e5f6/entity/efficiency | solar-study.pdf | temperature | visual |

### cross_doc_path

CQ4: From text in document A that mentions a concept, which visual evidence in document B is reachable through at most one co-occurrence hop on each side of a SAME_AS link?

| concept | minConfidence | fromFile | fromBlock | via | linkConfidence | toFile | toPage | toAsset | toType |
|---|---|---|---|---|---|---|---|---|---|
| a1b2c3d4e5f6/entity/temperature | 0.8 | solar-study.pdf | p1-1 | battery | 0.91 | battery-report.pdf | 2 | asset-0001 | kg:Chart |
| a1b2c3d4e5f6/entity/temperature | 0.8 | solar-study.pdf | p1-1 | efficiency | 0.91 | battery-report.pdf | 2 | asset-0001 | kg:Chart |

### evidence_for

Where does an edge between two nodes come from: method, model, confidence, page, text?

| s | o | edge | method | modelId | confidence | pageNumber | snippet |
|---|---|---|---|---|---|---|---|
| a1b2c3d4e5f6/block/p2-1 | a1b2c3d4e5f6/asset/asset-0002 | explains | llm-extraction | fixture-model | 0.86 | 2 | As Figure 2 shows, efficiency falls about 0.4% per degree. |
| a1b2c3d4e5f6/block/p2-1 | a1b2c3d4e5f6/asset/asset-0002 | refersToFigure | label-regex |  |  | 2 | As Figure 2 shows, efficiency falls about 0.4% per degree. |
