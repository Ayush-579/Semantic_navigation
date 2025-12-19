# Navigation Agent Design – Semantic Topic Mapping System


## 2. High-Level Architecture

Three-layer hybrid system:


- Rule-based parsing ensures exact structure: headings, numbering, cross‑refs.  
- Embedding-based semantic layer adds intelligence: clustering, similarity‑based attachment.
- Agent layer exposes a clean, topic‑centric interface over the enriched graph.

---

## 3. Structural Parser (Perception Layer)

`parse_document.py` reads `input.txt` and produces the initial graph.

### Heading Extraction

Detects multiple heading styles:

- Sections: `SECTION 1 AUTHORITY AND PURPOSE` → `id="1"`, `level=1`.
- Numbered topics: `1.1 Statutory Authority` → `id="1.1"`, parent `"1"`, `level=2`.
- Appendices: `APPENDIX B DEFINED TERMS` → `id="B"`, `level=1`.
- Unnumbered headings: ALL‑CAPS lines (e.g., `REGULATORY NOTES AND INTERPRETATIONS`) mapped to `UN…` ids.

Hierarchy is inferred from numeric patterns and heading order; the result is a tree/forest representing the document outline.

### Cross-reference Extraction

Within body text, the parser finds cross‑references like:

- “See Section 7” → `2.3 → 7`, `type="forward_ref"`.  
- “per GFSAF Topic 27” → `4.1 → 27`, `type="forward_ref"`.  
- Back‑references tracked via `references_in` fields.

These are stored as `ref_edges` in `topic_map.json` and drive the cross‑reference graph.

### Orphan Detection and Structural Issues

The parser also identifies:

- Orphan blocks: free‑text at the top or between headings (e.g., title block and metadata lines at the start).  
- Boundary ambiguities: adjacent headings with no body in between, e.g., heading at line N immediately followed by heading at N+1. 

Parser output (before semantics) already includes topics, cross‑refs, orphans, and a first pass of `boundary_ambiguity` issues.

---

## 4. Semantic Layer (AI Enhancement)

`semantic_layer.py` takes the parser output and `input.txt` lines, and enriches the graph using embeddings.

### 4.1 Semantic Subtopics

Long sections with dense content (e.g., Topic 12.3 “Pre-Certification Activities”) are split into semantic subtopics:

- Sentence/line embeddings are computed for each body line.  
- K-means (k=2) groups lines into semantically coherent clusters.  
- New child nodes are created: `12.3.sem1`, `12.3.sem2`, each with:
  - `parent_id = "12.3"`  
  - `status_flags = ["semantictopic"]`  
  - `body_lines` subsets shared from the parent.

These semantic topics appear in `topic_map.json` and are flagged in `ambiguity_report.csv` as:

- `issuetype = "boundaryambiguity"`  
- `detectedpattern = "semantic_clusters_in_section"` for Topic 12.3.

### 4.2 Orphan Attachment Suggestions

For each orphan block (e.g., title, version line, effective date block), the semantic layer:

- Embeds the orphan text and all topic headings/bodies.  
- Computes cosine similarity to rank candidate parents.  
- Populates `orphans` in `topic_map.json` with:

  - `candidateparents`: list of topic ids.  
  - `confidencescores`: similarity values.

Example:

- Orphan `"ZONE-C PORTFOLIO PROTECTION PROTOCOL ZCPP"` → candidate parent `2.1` with score ≈ 0.59.  
- Orphan `"Version 2.1"` → candidate parent `UN410` (end‑of‑document metadata) with low confidence.

Low-confidence attachments generate `orphanattachmentambiguous` issues in `ambiguity_report.csv` so a human can review.

### 4.3 Issue Expansion

Beyond parser boundary issues, the semantic layer adds:

- `semanticclustersinsection` for sections that were semantically split (e.g. 12.3).
- `orphanattachmentambiguous` for orphans whose best match is below a confidence threshold.

This gives a richer picture of topic boundaries and attachment suggestions without hard‑coding document‑specific heuristics.

---

## 5. Artifacts & Graph

`build_artifacts.py` consumes the enriched structure and generates:

1. `topic_map.json`  
   - `topics`: all headings + semantic topics (`12.3.sem1`, `12.3.sem2`).
   - `orphans`: orphan blocks with candidate parents + scores.
   - `ref_edges`: all cross‑references with direction and type.  
   - `issuessummary`: count of detected issues.

2. `ambiguity_report.csv`  
   - Rows for:
     - `boundaryambiguity` (adjacent headings).  
     - `semanticclustersinsection` (e.g. 12.3).  
     - `orphanattachmentambiguous` (e.g., title block, version, “012”).

3. `cross_reference_graph.dot` → `cross_reference_graph.pdf`  
   - Nodes for all topics (including semantic ones).
   - Directed edges for:
     - Hierarchy: parent → child.  
     - Cross‑refs: source → target.  
   - Visualizes how sections like 2.3 link to 7, 8, 12, etc.

---

## 6. Navigation Agent (API Layer)

`navigation_agent.py` loads `topic_map.json` and exposes high‑level navigation methods over the graph.

Example interface:


The agent:

- Loads the JSON and indexes topics by id.  
- Provides query helpers over children/parents/cross‑refs.  
- Surfaces AI‑derived metadata such as `status_flags` (semantic topics) and orphan suggestions.

In an extended setup, the same interface can be wrapped in LangChain as tools so an LLM can choose which navigation function to call based on a natural‑language question.

---

## 7. Why this is “intelligent navigation”

Compared to a plain outline, this design is “intelligent” because:

- It understands hierarchy (sections, topics, appendices) and exposes it programmatically. 
- It tracks cross‑references as a graph, enabling forward/backward navigation between related topics. 
- It detects boundary ambiguities and latent subtopics via clustering (e.g. 12.3 → semantic children).  
- It uses semantic similarity to propose where orphan blocks should belong and flags low‑confidence cases.  
- It centralizes all of this in a Navigation Agent API, which can be driven by code or an LLM-powered assistant.

This provides a solid, interview-ready explanation of the architecture and can be used directly as a README on GitHub.
