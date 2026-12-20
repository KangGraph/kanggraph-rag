from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Protocol

import pyoxigraph as ox
import rdflib.plugins.sparql
from rdflib import BNode, Dataset, Literal, URIRef
from rdflib.graph import ReadOnlyGraphAggregate

Row = dict[str, str | None]
Term = URIRef | Literal

# rdflib would otherwise try to fetch a FROM graph over HTTP when the dataset lacks it.
rdflib.plugins.sparql.SPARQL_LOAD_GRAPHS = False


class GraphStore(Protocol):
    name: str

    def load_turtle(self, path: Path, graph: str) -> None:
        """Load one document's Turtle file into the named graph ``graph``."""
        ...

    def query(
        self,
        sparql: str,
        graphs: Sequence[str],
        bindings: Mapping[str, Term] | None = None,
        max_rows: int | None = None,
    ) -> list[Row]:
        """Run a read-only SELECT over the union of ``graphs`` only.

        ``bindings`` fill query variables as RDF terms, never as text, so a value cannot
        change the query. Updates are refused by both libraries' query methods.
        """
        ...

    def triple_count(self) -> int: ...


def _plain(value: object) -> str | None:
    return None if value is None else str(value)


class RdflibStore:
    name = "rdflib"

    def __init__(self) -> None:
        self.dataset = Dataset()

    def load_turtle(self, path: Path, graph: str) -> None:
        self.dataset.graph(URIRef(graph)).parse(path, format="turtle")

    def query(self, sparql, graphs, bindings=None, max_rows=None) -> list[Row]:
        view = ReadOnlyGraphAggregate([self.dataset.graph(URIRef(g)) for g in graphs])
        result = view.query(sparql, initBindings=dict(bindings or {}))
        names = [str(v) for v in result.vars or []]
        return [
            {n: _plain(row[i]) for i, n in enumerate(names)} for row in islice(result, max_rows)
        ]

    def triple_count(self) -> int:
        return sum(1 for _ in self.dataset.quads((None, None, None, None)))


def to_oxigraph(term: Term) -> ox.NamedNode | ox.Literal:
    if isinstance(term, URIRef):
        return ox.NamedNode(str(term))
    if isinstance(term, Literal):
        if term.language:
            return ox.Literal(str(term), language=term.language)
        datatype = ox.NamedNode(str(term.datatype)) if term.datatype else None
        return ox.Literal(str(term), datatype=datatype)
    if isinstance(term, BNode):
        raise TypeError("blank nodes cannot be bound")
    raise TypeError(f"cannot bind {type(term).__name__}")


class OxigraphStore:
    name = "oxigraph"

    def __init__(self, path: Path | None = None) -> None:
        self.store = ox.Store(str(path)) if path else ox.Store()

    def load_turtle(self, path: Path, graph: str) -> None:
        self.store.load(path=str(path), format=ox.RdfFormat.TURTLE, to_graph=ox.NamedNode(graph))

    def query(self, sparql, graphs, bindings=None, max_rows=None) -> list[Row]:
        nodes = [ox.NamedNode(g) for g in graphs]
        solutions = self.store.query(
            sparql,
            default_graph=nodes,
            named_graphs=nodes,
            substitutions={ox.Variable(k): to_oxigraph(v) for k, v in (bindings or {}).items()},
        )
        names = [v.value for v in solutions.variables]
        rows = []
        for solution in islice(solutions, max_rows):
            rows.append({n: None if solution[n] is None else solution[n].value for n in names})
        return rows

    def triple_count(self) -> int:
        return len(self.store)


STORES = {"rdflib": RdflibStore, "oxigraph": OxigraphStore}


def make_store(name: str) -> GraphStore:
    if name not in STORES:
        raise ValueError(f"unknown store {name!r}")
    return STORES[name]()
