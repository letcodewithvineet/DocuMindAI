from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Any
import unicodedata

from documind.retrieval import SearchResult

VISUALIZATION_TYPES = (
    "bar",
    "pie",
    "donut",
    "line",
    "timeline",
    "flowchart",
    "mind_map",
    "comparison_table",
    "kpi",
    "word_cloud",
    "knowledge_graph",
    "none",
)

ITEM_TYPES = frozenset(
    {
        "bar",
        "pie",
        "donut",
        "line",
        "timeline",
        "comparison_table",
        "kpi",
        "word_cloud",
    }
)
NUMERIC_TYPES = frozenset({"bar", "pie", "donut", "line", "kpi", "word_cloud"})
GRAPH_TYPES = frozenset({"flowchart", "mind_map", "knowledge_graph"})
WORD_CLOUD_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "among",
        "and",
        "are",
        "been",
        "before",
        "being",
        "but",
        "could",
        "for",
        "from",
        "have",
        "is",
        "its",
        "into",
        "more",
        "most",
        "other",
        "over",
        "some",
        "such",
        "than",
        "that",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "was",
        "were",
        "which",
        "while",
        "with",
        "would",
    }
)
MAX_VISUAL_ITEMS = 50
MAX_GRAPH_NODES = 40
MAX_GRAPH_EDGES = 80


class VisualValidationError(ValueError):
    """Raised when a proposed visual is unsupported or lacks source evidence."""


@dataclass(frozen=True)
class SourceCitation:
    source: str
    page: int

    def format(self) -> str:
        return f"[{self.source}, p. {self.page}]"


@dataclass(frozen=True)
class VisualItem:
    label: str
    value: str | float
    evidence: str
    citations: tuple[SourceCitation, ...]
    when: str | None = None


@dataclass(frozen=True)
class VisualNode:
    id: str
    label: str
    evidence: str
    citations: tuple[SourceCitation, ...]


@dataclass(frozen=True)
class VisualEdge:
    source_id: str
    target_id: str
    label: str
    evidence: str
    citations: tuple[SourceCitation, ...]


@dataclass(frozen=True)
class VisualizationSpec:
    kind: str
    title: str
    items: tuple[VisualItem, ...] = ()
    nodes: tuple[VisualNode, ...] = ()
    edges: tuple[VisualEdge, ...] = ()


@dataclass(frozen=True)
class VisualAnalysis:
    answer: str
    visualization: VisualizationSpec


def parse_visual_analysis(
    payload: Any,
    contexts: list[SearchResult],
) -> VisualAnalysis:
    if not isinstance(payload, dict) or set(payload) != {"answer", "visualization"}:
        raise VisualValidationError("Visual response must contain answer and visualization.")

    answer = payload["answer"]
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000:
        raise VisualValidationError("Visual response did not contain a valid answer.")

    raw_visual = payload["visualization"]
    if not isinstance(raw_visual, dict):
        raise VisualValidationError("Visualization data must be an object.")
    kind = raw_visual.get("type")
    title = raw_visual.get("title")
    if kind not in VISUALIZATION_TYPES:
        raise VisualValidationError("The requested visualization type is unsupported.")
    if not isinstance(title, str) or not title.strip() or len(title) > 160:
        raise VisualValidationError("Visualization title is missing or too long.")

    allowed_sources = {
        (result.chunk.source, result.chunk.page_number) for result in contexts
    }
    context_text: dict[tuple[str, int], str] = {}
    for result in contexts:
        key = (result.chunk.source, result.chunk.page_number)
        existing = context_text.get(key)
        context_text[key] = (
            f"{existing}\n{result.chunk.text}" if existing else result.chunk.text
        )
    if kind in ITEM_TYPES:
        if set(raw_visual) - {"type", "title", "items"}:
            raise VisualValidationError("Unexpected fields in visualization data.")
        raw_items = raw_visual.get("items")
        if kind == "word_cloud":
            items = _word_frequency_items(contexts)
        else:
            if not isinstance(raw_items, list) or not raw_items:
                raise VisualValidationError("This visualization needs evidence items.")
            if len(raw_items) > MAX_VISUAL_ITEMS:
                raise VisualValidationError(
                    "Too many items were returned for one visualization."
                )
            items = tuple(
                _parse_item(item, kind, allowed_sources, context_text)
                for item in raw_items
            )
        _validate_item_count(kind, items)
        if kind in {"pie", "donut"} and (
            any(float(item.value) < 0 for item in items)
            or sum(float(item.value) for item in items) <= 0
        ):
            raise VisualValidationError(
                "A pie or donut chart needs non-negative values with a positive total."
            )
        return VisualAnalysis(
            answer=answer.strip(),
            visualization=VisualizationSpec(kind, title.strip(), items=items),
        )

    if kind in GRAPH_TYPES:
        if set(raw_visual) - {"type", "title", "nodes", "edges"}:
            raise VisualValidationError("Unexpected fields in visualization data.")
        raw_nodes = raw_visual.get("nodes")
        raw_edges = raw_visual.get("edges")
        if not isinstance(raw_nodes, list) or not 2 <= len(raw_nodes) <= MAX_GRAPH_NODES:
            raise VisualValidationError("A relationship visual needs 2 to 40 nodes.")
        if not isinstance(raw_edges, list) or not 1 <= len(raw_edges) <= MAX_GRAPH_EDGES:
            raise VisualValidationError("A relationship visual needs cited connections.")
        nodes = tuple(
            _parse_node(node, allowed_sources, context_text) for node in raw_nodes
        )
        node_ids = {node.id for node in nodes}
        if len(node_ids) != len(nodes):
            raise VisualValidationError("Graph nodes must have unique identifiers.")
        edges = tuple(
            _parse_edge(edge, node_ids, allowed_sources, context_text)
            for edge in raw_edges
        )
        return VisualAnalysis(
            answer=answer.strip(),
            visualization=VisualizationSpec(
                kind,
                title.strip(),
                nodes=nodes,
                edges=edges,
            ),
        )

    if set(raw_visual) - {"type", "title"}:
        raise VisualValidationError("An empty visualization cannot include data.")
    return VisualAnalysis(
        answer=answer.strip(),
        visualization=VisualizationSpec(kind, title.strip()),
    )


def _parse_citations(
    value: Any,
    allowed_sources: set[tuple[str, int]],
) -> tuple[SourceCitation, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 10:
        raise VisualValidationError("Every visual value must include source citations.")
    citations: list[SourceCitation] = []
    for citation in value:
        if not isinstance(citation, dict) or set(citation) != {"source", "page"}:
            raise VisualValidationError("A source citation has an invalid shape.")
        source = citation["source"]
        page = citation["page"]
        if (
            not isinstance(source, str)
            or not source.strip()
            or not isinstance(page, int)
            or isinstance(page, bool)
            or page < 1
        ):
            raise VisualValidationError("A source citation is invalid.")
        if (source, page) not in allowed_sources:
            raise VisualValidationError(
                "A visual value cites a document page that was not retrieved."
            )
        reference = SourceCitation(source, page)
        if reference not in citations:
            citations.append(reference)
    return tuple(citations)


def _parse_item(
    raw_item: Any,
    kind: str,
    allowed_sources: set[tuple[str, int]],
    context_text: dict[tuple[str, int], str],
) -> VisualItem:
    if not isinstance(raw_item, dict) or set(raw_item) - {
        "label",
        "value",
        "evidence",
        "when",
        "citations",
    }:
        raise VisualValidationError("A visualization item has an invalid shape.")
    label = raw_item.get("label")
    value = raw_item.get("value")
    when = raw_item.get("when")
    if not isinstance(label, str) or not label.strip() or len(label) > 160:
        raise VisualValidationError("A visualization item is missing its label.")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise VisualValidationError("A visualization item has an invalid value.")
    if isinstance(value, str):
        if not value.strip() or len(value) > 500:
            raise VisualValidationError("A visualization item has an invalid text value.")
    elif not math.isfinite(float(value)):
        raise VisualValidationError("Numeric visualization values must be finite.")
    if kind in NUMERIC_TYPES and not isinstance(value, (int, float)):
        raise VisualValidationError("This chart requires numeric values.")
    evidence = _parse_evidence(raw_item.get("evidence"))
    if kind == "timeline":
        if (
            not isinstance(when, str)
            or not when.strip()
            or len(when) > 120
            or not isinstance(value, str)
        ):
            raise VisualValidationError(
                "Timeline events require an evidence-based date and event description."
            )
    elif kind == "line" and (
        not isinstance(when, str) or not when.strip() or len(when) > 120
    ):
        raise VisualValidationError("A trend chart requires a date or time for each value.")
    elif when is not None:
        if not isinstance(when, str) or not when.strip() or len(when) > 120:
            raise VisualValidationError("A visualization date or time is invalid.")

    citations = _parse_citations(raw_item.get("citations"), allowed_sources)
    _validate_evidence(evidence, citations, context_text)
    if kind in NUMERIC_TYPES and kind != "word_cloud":
        _validate_numeric_evidence(float(value), evidence)

    return VisualItem(
        label=label.strip(),
        value=float(value) if isinstance(value, (int, float)) else value.strip(),
        evidence=evidence,
        when=when.strip() if isinstance(when, str) else None,
        citations=citations,
    )


def _validate_item_count(kind: str, items: tuple[VisualItem, ...]) -> None:
    minimum = 2 if kind in {"bar", "pie", "donut", "line", "word_cloud"} else 1
    if len(items) < minimum:
        raise VisualValidationError(
            f"A {kind.replace('_', ' ')} needs at least {minimum} evidence items."
        )
    if kind == "kpi" and len(items) > 8:
        raise VisualValidationError("A KPI dashboard can show at most eight values.")
    if kind == "word_cloud" and any(float(item.value) <= 0 for item in items):
        raise VisualValidationError("Word frequency values must be greater than zero.")


def _word_frequency_items(contexts: list[SearchResult]) -> tuple[VisualItem, ...]:
    frequencies: Counter[str] = Counter()
    citations: dict[str, set[SourceCitation]] = defaultdict(set)
    for result in contexts:
        page_citation = SourceCitation(result.chunk.source, result.chunk.page_number)
        for word in re.findall(r"\b[a-zA-Z][a-zA-Z'-]{2,}\b", result.chunk.text):
            term = word.casefold().strip("'-")
            if len(term) < 3 or term in WORD_CLOUD_STOPWORDS:
                continue
            frequencies[term] += 1
            citations[term].add(page_citation)

    return tuple(
        VisualItem(
            label=term,
            value=float(count),
            evidence=term,
            citations=tuple(
                sorted(citations[term], key=lambda citation: (citation.source, citation.page))
            ),
        )
        for term, count in sorted(
            frequencies.items(),
            key=lambda entry: (-entry[1], entry[0]),
        )[:MAX_VISUAL_ITEMS]
    )


def _parse_node(
    raw_node: Any,
    allowed_sources: set[tuple[str, int]],
    context_text: dict[tuple[str, int], str],
) -> VisualNode:
    if not isinstance(raw_node, dict) or set(raw_node) != {
        "id",
        "label",
        "evidence",
        "citations",
    }:
        raise VisualValidationError("A graph node has an invalid shape.")
    node_id = raw_node["id"]
    label = raw_node["label"]
    evidence = _parse_evidence(raw_node["evidence"])
    if (
        not isinstance(node_id, str)
        or not node_id.strip()
        or len(node_id) > 64
        or not isinstance(label, str)
        or not label.strip()
        or len(label) > 120
    ):
        raise VisualValidationError("A graph node is missing a valid identifier or label.")
    citations = _parse_citations(raw_node["citations"], allowed_sources)
    _validate_evidence(evidence, citations, context_text)
    return VisualNode(
        node_id.strip(),
        label.strip(),
        evidence,
        citations,
    )


def _parse_edge(
    raw_edge: Any,
    node_ids: set[str],
    allowed_sources: set[tuple[str, int]],
    context_text: dict[tuple[str, int], str],
) -> VisualEdge:
    if not isinstance(raw_edge, dict) or set(raw_edge) != {
        "from",
        "to",
        "label",
        "evidence",
        "citations",
    }:
        raise VisualValidationError("A graph connection has an invalid shape.")
    source_id = raw_edge["from"]
    target_id = raw_edge["to"]
    label = raw_edge["label"]
    evidence = _parse_evidence(raw_edge["evidence"])
    if (
        not isinstance(source_id, str)
        or not isinstance(target_id, str)
        or source_id not in node_ids
        or target_id not in node_ids
        or source_id == target_id
        or not isinstance(label, str)
        or len(label) > 120
    ):
        raise VisualValidationError("A graph connection references invalid nodes.")
    citations = _parse_citations(raw_edge["citations"], allowed_sources)
    _validate_evidence(evidence, citations, context_text)
    return VisualEdge(
        source_id,
        target_id,
        label.strip(),
        evidence,
        citations,
    )


def _parse_evidence(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise VisualValidationError("Every visual element needs an exact evidence quote.")
    return value.strip()


def _validate_evidence(
    evidence: str,
    citations: tuple[SourceCitation, ...],
    context_text: dict[tuple[str, int], str],
) -> None:
    quote = _normalize_evidence(evidence)
    if not any(
        quote
        in _normalize_evidence(context_text[(citation.source, citation.page)])
        for citation in citations
    ):
        raise VisualValidationError(
            "The evidence quote does not appear on any cited retrieved page."
        )


def _normalize_evidence(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.replace("\ufffd", "-")
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015"):
        normalized = normalized.replace(dash, "-")
    return " ".join(normalized.split())


def _validate_numeric_evidence(value: float, evidence: str) -> None:
    pattern = (
        r"(?<![\w.])(?P<number>[-+]?(?:\d{1,3}(?:,\d{3})+|"
        r"\d{1,2}(?:,\d{2})*,\d{3}|\d+)(?:\.\d+)?)"
        r"(?:\s*(?P<scale>k|m|b|lakh|lakhs|lac|lacs|crore|crores|cr))?"
        r"(?:\s*%)?(?!\w|[.,]\d)"
    )
    scale_factors = {
        "k": 1_000,
        "m": 1_000_000,
        "b": 1_000_000_000,
        "lakh": 100_000,
        "lakhs": 100_000,
        "lac": 100_000,
        "lacs": 100_000,
        "crore": 10_000_000,
        "crores": 10_000_000,
        "cr": 10_000_000,
    }
    for match in re.finditer(pattern, evidence):
        number = float(match.group("number").replace(",", ""))
        scale = scale_factors.get((match.group("scale") or "").casefold(), 1)
        if math.isclose(value, number, rel_tol=1e-9, abs_tol=1e-9) or math.isclose(
            value,
            number * scale,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            return
    raise VisualValidationError(
        "A chart value must appear explicitly in its cited evidence quote."
    )


def evidence_rows(spec: VisualizationSpec) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in spec.items:
        rows.append(
            {
                "Item": item.label,
                "Value": str(item.value),
                "Evidence quote": item.evidence,
                "When": item.when or "",
                "Sources": "; ".join(citation.format() for citation in item.citations),
            }
        )
    for node in spec.nodes:
        rows.append(
            {
                "Item": node.label,
                "Value": "Entity",
                "Evidence quote": node.evidence,
                "When": "",
                "Sources": "; ".join(citation.format() for citation in node.citations),
            }
        )
    for edge in spec.edges:
        rows.append(
            {
                "Item": f"{edge.source_id} → {edge.target_id}",
                "Value": edge.label or "Related",
                "Evidence quote": edge.evidence,
                "When": "",
                "Sources": "; ".join(citation.format() for citation in edge.citations),
            }
        )
    return rows


def build_visual_figure(spec: VisualizationSpec):
    import plotly.graph_objects as go

    if spec.kind == "none":
        return None
    if spec.kind == "comparison_table" or spec.kind == "kpi":
        return None
    if spec.kind in GRAPH_TYPES:
        return _build_graph_figure(spec, go)

    labels = [item.label for item in spec.items]
    values = (
        [float(item.value) for item in spec.items]
        if spec.kind in NUMERIC_TYPES
        else []
    )
    citations = [
        "; ".join(citation.format() for citation in item.citations)
        for item in spec.items
    ]
    figure = go.Figure()
    if spec.kind == "bar":
        figure.add_trace(
            go.Bar(
                x=labels,
                y=values,
                customdata=citations,
                hovertemplate="%{x}: %{y}<br>%{customdata}<extra></extra>",
            )
        )
        figure.update_yaxes(title="Value")
    elif spec.kind in {"pie", "donut"}:
        figure.add_trace(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55 if spec.kind == "donut" else 0,
                customdata=citations,
                hovertemplate="%{label}: %{value}<br>%{customdata}<extra></extra>",
            )
        )
    elif spec.kind == "line":
        figure.add_trace(
            go.Scatter(
                x=[item.when for item in spec.items],
                y=values,
                text=labels,
                customdata=citations,
                mode="lines+markers",
                hovertemplate="%{text}<br>%{x}: %{y}<br>%{customdata}<extra></extra>",
            )
        )
        figure.update_yaxes(title="Value")
    elif spec.kind == "timeline":
        figure.add_trace(
            go.Scatter(
                x=[item.when for item in spec.items],
                y=["Events"] * len(spec.items),
                text=[item.label for item in spec.items],
                customdata=[
                    [
                        str(item.value),
                        "; ".join(citation.format() for citation in item.citations),
                    ]
                    for item in spec.items
                ],
                mode="markers+text",
                textposition="top center",
                marker={"size": 14, "color": "#4263eb"},
                hovertemplate=(
                    "%{x}<br>%{text}<br>%{customdata[0]}"
                    "<br>%{customdata[1]}<extra></extra>"
                ),
            )
        )
        figure.update_xaxes(type="category", tickangle=-25)
        figure.update_yaxes(visible=False)
    elif spec.kind == "word_cloud":
        figure.add_trace(
            go.Scatter(
                x=[index % 5 for index in range(len(spec.items))],
                y=[-(index // 5) for index in range(len(spec.items))],
                text=labels,
                mode="text",
                customdata=[
                    [value, citation]
                    for value, citation in zip(values, citations)
                ],
                textfont={
                    "size": [
                        max(12, min(42, 12 + int(math.sqrt(value) * 4)))
                        for value in values
                    ],
                    "color": "#4263eb",
                },
                hovertemplate="%{text}: %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            )
        )
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
    else:
        raise VisualValidationError("This visualization cannot be rendered.")

    figure.update_layout(
        title=spec.title,
        template="plotly_white",
        height=420,
        margin={"l": 24, "r": 24, "t": 64, "b": 50},
        showlegend=spec.kind in {"pie", "donut"},
    )
    return figure


def _build_graph_figure(spec: VisualizationSpec, go: Any):
    count = len(spec.nodes)
    if spec.kind == "flowchart":
        positions = [(0.0, -float(index)) for index in range(count)]
    elif spec.kind == "mind_map":
        positions = [(0.0, 0.0)]
        positions.extend(
            (
                1.8 * math.cos(2 * math.pi * index / (count - 1)),
                1.8 * math.sin(2 * math.pi * index / (count - 1)),
            )
            for index in range(count - 1)
        )
    else:
        positions = [
            (
                math.cos(2 * math.pi * index / count),
                math.sin(2 * math.pi * index / count),
            )
            for index in range(count)
        ]
    position_by_id = {
        node.id: positions[index] for index, node in enumerate(spec.nodes)
    }

    figure = go.Figure()
    for edge in spec.edges:
        x1, y1 = position_by_id[edge.source_id]
        x2, y2 = position_by_id[edge.target_id]
        figure.add_trace(
            go.Scatter(
                x=[x1, x2],
                y=[y1, y2],
                mode="lines",
                line={"color": "#a9b5ca", "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if spec.kind == "flowchart":
            figure.add_annotation(
                x=x2,
                y=y2,
                ax=x1,
                ay=y1,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1.5,
                arrowcolor="#71809a",
                text=edge.label,
                font={"size": 10, "color": "#52627a"},
            )

    figure.add_trace(
        go.Scatter(
            x=[point[0] for point in positions],
            y=[point[1] for point in positions],
            text=[node.label for node in spec.nodes],
            customdata=[
                "; ".join(citation.format() for citation in node.citations)
                for node in spec.nodes
            ],
            mode="markers+text",
            textposition="top center",
            marker={
                "size": 22,
                "color": "#4263eb",
                "line": {"color": "white", "width": 2},
            },
            hovertemplate="%{text}<br>%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    figure.update_layout(
        title=spec.title,
        template="plotly_white",
        height=460,
        margin={"l": 24, "r": 24, "t": 64, "b": 40},
        xaxis={"visible": False, "fixedrange": True},
        yaxis={"visible": False, "fixedrange": True},
        showlegend=False,
    )
    return figure
