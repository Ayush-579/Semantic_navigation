import json
import csv
import networkx as nx

from parse_document import parse_document
from semantic_layer import (
    add_semantic_topics_and_orphans,
    resolve_missing_children_semantically,
)

# ---------- Helpers ----------

def sanitize_label(text: str) -> str:
    """
    Remove or replace characters that cause issues in DOT labels.
    pydot complains about ':' in unquoted labels, so replace with ' -'.
    """
    return text.replace(":", " -")


# ---------- Main pipeline ----------

def build_all():
    # 1) Structural parse
    topics, orphans, issues, cross_refs = parse_document("input.txt")
    issue_counter_start = max([iss.issue_id for iss in issues], default=0) + 1

    # 2) Load lines for semantic layer
    with open("input.txt", "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    # 3) AI semantic layer: semantic topics + orphan attachment
    topics, orphans, issues, issue_counter = add_semantic_topics_and_orphans(
        lines, topics, orphans, issues, issue_counter_start
    )

    # 4) AI semantic layer: generic missing-child resolution
    issues, issue_counter = resolve_missing_children_semantically(
        lines, topics, issues, cross_refs, issue_counter
    )

    # 5) Build artifacts
    build_topic_map_json(topics, orphans, issues)
    build_cross_reference_graph(topics, cross_refs)
    build_ambiguity_report_csv(issues)


# ---------- JSON ----------

def build_topic_map_json(topics, orphans, issues, out_path="topic_map.json"):
    data = {
        "document_id": "doc_001",
        "topics": [],
        "orphans": [],
        "issues_summary": len(issues),
    }

    for tid, t in topics.items():
        data["topics"].append(
            {
                "id": t.id,
                "raw_heading": t.raw_heading,
                "title": t.title,
                "level": t.level,
                "parent_id": t.parent_id,
                "children": t.children,
                "line_index": t.line_index,
                "body_lines": t.body_lines,
                "references_out": t.references_out,
                "references_in": t.references_in,
                "ref_edges": [
                    {"target": trg, "type": rel} for trg, rel in t.ref_edges
                ],
                "status_flags": t.status_flags,
            }
        )

    for o in orphans:
        data["orphans"].append(
            {
                "block_id": o.block_id,
                "start_line": o.start_line,
                "end_line": o.end_line,
                "text_excerpt": o.text_excerpt,
                "candidate_parents": o.candidate_parents,
                "confidence_scores": o.confidence_scores,
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ---------- Graph (DOT) ----------

def build_cross_reference_graph(topics, cross_refs, out_dot="cross_reference_graph.dot"):
    G = nx.DiGraph()
    existing_ids = set(topics.keys())

    # Topic and semantic topic nodes
    for tid, t in topics.items():
        node_type = "topic"
        if "semantic_topic" in t.status_flags:
            node_type = "semantic_topic"
        label = sanitize_label(f"{tid}: {t.title}")
        G.add_node(tid, label=label, type=node_type)

    # Ghost nodes for missing targets
    for src, target, relation_type, _ in cross_refs:
        if target not in existing_ids:
            label = sanitize_label(f"{target} (missing)")
            G.add_node(target, label=label, type="missing")

    # Hierarchy edges: parent -> child
    for tid, t in topics.items():
        if t.parent_id:
            G.add_edge(t.parent_id, tid, type="hierarchy")

    # Cross-reference edges
    for src, target, relation_type, _ in cross_refs:
        if src not in G:
            G.add_node(src, label=sanitize_label(src), type="global")
        G.add_edge(src, target, type=relation_type)

    nx.drawing.nx_pydot.write_dot(G, out_dot)


# ---------- CSV ----------

def build_ambiguity_report_csv(issues, out_csv="ambiguity_report.csv"):
    fieldnames = [
        "issue_id",
        "document_id",
        "location_line",
        "topic_context",
        "issue_type",
        "evidence_text_excerpt",
        "detected_pattern",
        "proposed_resolution",
        "confidence",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for iss in issues:
            writer.writerow(
                {
                    "issue_id": iss.issue_id,
                    "document_id": "doc_001",
                    "location_line": iss.location_line,
                    "topic_context": iss.topic_context or "",
                    "issue_type": iss.issue_type,
                    "evidence_text_excerpt": iss.evidence,
                    "detected_pattern": iss.detected_pattern,
                    "proposed_resolution": iss.proposed_resolution,
                    "confidence": iss.confidence,
                }
            )


if __name__ == "__main__":
    build_all()
    print(
        "Artifacts written: topic_map.json, cross_reference_graph.dot, ambiguity_report.csv"
    )
