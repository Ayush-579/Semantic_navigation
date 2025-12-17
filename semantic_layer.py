from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import numpy as np

from parse_document import Topic, OrphanBlock, Issue

def compute_embeddings(model, texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384))
    return model.encode(texts, normalize_embeddings=True)

def build_paragraphs(lines: List[str], topics: Dict[str, Topic]):
    topic_paras = {}
    for tid, t in topics.items():
        if not t.body_lines:
            continue
        paras = []
        for idx in t.body_lines:
            paras.append((f"{tid}_line_{idx}", lines[idx]))
        topic_paras[tid] = paras
    return topic_paras

def add_semantic_topics_and_orphans(
    lines: List[str],
    topics: Dict[str, Topic],
    orphans: List[OrphanBlock],
    issues: List[Issue],
    issue_counter_start: int
):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    issue_counter = issue_counter_start

    topic_paras = build_paragraphs(lines, topics)

    for tid, paras in topic_paras.items():
        if len(paras) < 20:
            continue
        texts = [p[1] for p in paras]
        emb = compute_embeddings(model, texts)
        k = 2
        if emb.shape[0] < k:
            continue
        kmeans = KMeans(n_clusters=k, random_state=0).fit(emb)
        labels = kmeans.labels_

        for cluster_idx in range(k):
            cluster_indices = [i for i, lbl in enumerate(labels) if lbl == cluster_idx]
            if not cluster_indices:
                continue
            sub_id = f"{tid}.sem{cluster_idx+1}"
            title = f"Semantic subtopic {cluster_idx+1} of {tid}"

            topics[sub_id] = Topic(
                id=sub_id,
                raw_heading=title,
                title=title,
                level=topics[tid].level + 1,
                line_index=topics[tid].line_index,
                parent_id=tid,
                children=[],
                body_lines=[topics[tid].body_lines[i] for i in cluster_indices],
                references_out=[],
                references_in=[],
                ref_edges=[],
                status_flags=["semantic_topic"]
            )
            topics[tid].children.append(sub_id)

        issues.append(
            Issue(
                issue_id=issue_counter,
                issue_type="boundary_ambiguity",
                location_line=topics[tid].line_index,
                topic_context=tid,
                evidence=f"Topic {tid} clustered into {k} semantic groups.",
                detected_pattern="semantic_clusters_in_section",
                proposed_resolution="Consider splitting into separate numbered topics.",
                confidence=0.75
            )
        )
        issue_counter += 1

    all_topic_ids = list(topics.keys())
    all_topic_texts = []
    for tid in all_topic_ids:
        t = topics[tid]
        if t.body_lines:
            all_topic_texts.append(" ".join(lines[i] for i in t.body_lines[:5]))
        else:
            all_topic_texts.append(t.title)

    topic_emb = compute_embeddings(model, all_topic_texts)

    for o in orphans:
        orphan_text = o.text_excerpt
        orphan_emb = compute_embeddings(model, [orphan_text])
        if topic_emb.shape[0] == 0:
            continue
        sims = np.dot(topic_emb, orphan_emb[0])
        top_idx = int(np.argmax(sims))
        top_score = float(sims[top_idx])
        o.candidate_parents = [all_topic_ids[top_idx]]
        o.confidence_scores = [top_score]

        if top_score < 0.6:
            issues.append(
                Issue(
                    issue_id=issue_counter,
                    issue_type="orphan_attachment_ambiguous",
                    location_line=o.start_line,
                    topic_context=None,
                    evidence=f"Orphan block '{o.text_excerpt[:50]}...' weakly matches topics (score {top_score:.2f}).",
                    detected_pattern="low_similarity_orphan",
                    proposed_resolution="Manually review and attach this orphan block.",
                    confidence=0.7
                )
            )
            issue_counter += 1

    return topics, orphans, issues, issue_counter

def resolve_missing_children_semantically(
    lines: List[str],
    topics: Dict[str, Topic],
    issues: List[Issue],
    cross_refs_raw: List[Tuple[str, str, str, int]],
    issue_counter_start: int
):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    issue_counter = issue_counter_start

    missing_ids = set()
    for iss in issues:
        if iss.issue_type == "missing_topic":
            m = iss.evidence.split()[-1]
            missing_ids.add(m)

    if not missing_ids:
        return issues, issue_counter

    for src, target, relation_type, line_idx in cross_refs_raw:
        if target not in missing_ids:
            continue

        parts = target.split(".")
        root = parts[0]
        depth = len(parts)

        sibling_ids = [
            tid for tid in topics.keys()
            if tid.startswith(root + ".") and len(tid.split(".")) == depth
        ]
        if not sibling_ids:
            continue

        sibling_texts = []
        for sid in sibling_ids:
            t = topics[sid]
            if t.body_lines:
                sibling_texts.append(" ".join(lines[i] for i in t.body_lines[:5]))
            else:
                sibling_texts.append(t.title)

        siblings_emb = compute_embeddings(model, sibling_texts)
        ref_context = lines[line_idx]
        ref_emb = compute_embeddings(model, [ref_context])
        sims = np.dot(siblings_emb, ref_emb[0])
        best_idx = int(np.argmax(sims))
        best_id = sibling_ids[best_idx]
        best_score = float(sims[best_idx])

        issues.append(
            Issue(
                issue_id=issue_counter,
                issue_type="unresolved_reference",
                location_line=line_idx,
                topic_context=src,
                evidence=f"Reference to missing {target} at line {line_idx}. Best semantic sibling match: {best_id} (score {best_score:.2f}).",
                detected_pattern="missing_child_semantic_suggestion",
                proposed_resolution=f"Create ghost node {target}; suggest mapping to sibling {best_id}.",
                confidence=0.8
            )
        )
        issue_counter += 1

    return issues, issue_counter
