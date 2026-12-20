Machine: Darwin arm64. Python 3.12.15, rdflib 7.6.0, pyoxigraph 0.5.13. Each cell is a separate process. Query times are the median of 5 runs. RSS is the process high-water mark.

### One 28-page document

#### 2 entities per text block: 9,657 triples, 558 KiB Turtle

| measure | rdflib | oxigraph |
|---|---|---|
| load Turtle file (ms) | 180 | 17 |
| RSS before load (MiB) | 41.3 | 41.4 |
| RSS peak (MiB) | 57.0 | 47.7 |
| RSS added by the graph (MiB) | 15.6 | 6.3 |
| assets_on_page | 7.8 ms (9 rows) | 0.3 ms (9 rows) |
| text_referring_to | 11.8 ms (1 rows) | 0.6 ms (1 rows) |
| section_items | 9.3 ms (64 rows) | 0.6 ms (64 rows) |
| section_items (native binding) | 7.6 ms (64 rows) | 30.0 ms (64 rows) |
| section_trail | 5.4 ms (1 rows) | 0.1 ms (1 rows) |
| evidence_for | 18.7 ms (2 rows) | 0.2 ms (2 rows) |
| depicts_or_explains | 43.5 ms (1 rows) | 0.7 ms (1 rows) |
| co_occurring | 15.5 ms (3 rows) | 0.2 ms (3 rows) |

#### 8 entities per text block: 66,171 triples, 4,123 KiB Turtle

| measure | rdflib | oxigraph |
|---|---|---|
| load Turtle file (ms) | 1184 | 124 |
| RSS before load (MiB) | 41.4 | 41.4 |
| RSS peak (MiB) | 125.1 | 74.3 |
| RSS added by the graph (MiB) | 83.7 | 32.8 |
| assets_on_page | 7.2 ms (9 rows) | 0.3 ms (9 rows) |
| text_referring_to | 11.5 ms (1 rows) | 0.6 ms (1 rows) |
| section_items | 8.5 ms (64 rows) | 0.6 ms (64 rows) |
| section_items (native binding) | 7.5 ms (64 rows) | 229.7 ms (64 rows) |
| section_trail | 5.2 ms (1 rows) | 0.1 ms (1 rows) |
| evidence_for | 58.6 ms (2 rows) | 0.2 ms (2 rows) |
| depicts_or_explains | 302.0 ms (1 rows) | 7.9 ms (1 rows) |
| co_occurring | 26.7 ms (66 rows) | 1.0 ms (66 rows) |

### CQ4 across documents of one user

| documents | triples | store | load (ms) | RSS peak (MiB) | bounded, at most 3 hops | unbounded kg:coOccursWith* |
|---|---|---|---|---|---|---|
| 2 | 19,551 | rdflib | 347 | 70.2 | 2737.0 ms (4 rows) | over 60 s (stopped) |
| 2 | 19,551 | oxigraph | 35 | 51.6 | 1.1 ms (4 rows) | 46.1 ms (864 rows) |
| 5 | 49,175 | rdflib | not reached | not reached | over 60 s (stopped) | over 60 s (stopped) |
| 5 | 49,175 | oxigraph | 94 | 64.0 | 1.3 ms (4 rows) | 131.4 ms (1704 rows) |
| 10 | 98,445 | rdflib | not reached | not reached | over 60 s (stopped) | over 60 s (stopped) |
| 10 | 98,445 | oxigraph | 204 | 84.4 | 1.5 ms (4 rows) | 197.6 ms (1704 rows) |
