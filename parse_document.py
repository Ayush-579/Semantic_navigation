import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

@dataclass
class Topic:
    id: str
    raw_heading: str
    title: str
    level: int
    line_index: int
    parent_id: Optional[str]
    children: List[str]
    body_lines: List[int]
    references_out: List[str]
    references_in: List[str]
    ref_edges: List[Tuple[str, str]]  # (target_id, relation_type)
    status_flags: List[str]

@dataclass
class OrphanBlock:
    block_id: str
    start_line: int
    end_line: int
    text_excerpt: str
    candidate_parents: List[str]
    confidence_scores: List[float]

@dataclass
class Issue:
    issue_id: int
    issue_type: str
    location_line: int
    topic_context: Optional[str]
    evidence: str
    detected_pattern: str
    proposed_resolution: str
    confidence: float

# ----- Heading patterns -----

# SECTION 1: AUTHORITY AND PURPOSE
SECTION_REGEX = re.compile(
    r'^\s*SECTION\s+(?P<num>\d+)\s*[:\-]\s*(?P<title>.+)$',
    re.IGNORECASE
)

# Numeric headings: "1.1 Statutory Authority", "18.3 Special Cases", "Topic 5.1 – Title"
TOPIC_REGEX = re.compile(
    r'^\s*(?:Topic|Section|SECTION)?\s*'
    r'(?P<num>\d+(?:\.\d+)*)'
    r'[:\.\s\-]+(?P<title>.+)$',
    re.IGNORECASE
)

# Appendices: "APPENDIX A: ZONE-C ADVISOR EXAMINATION TOPICS"
APPENDIX_REGEX = re.compile(
    r'^\s*APPENDIX\s+'
    r'(?P<letter>[A-Z])'
    r'[\.\s:,-]+(?P<title>.+)$',
    re.IGNORECASE
)

# Very simple unnumbered headings: ALL CAPS lines
UNNUMBERED_HEADING_REGEX = re.compile(r'^[A-Z][A-Z\s\-]{3,}$')

# Cross-references: "See Topic 12.3", "as detailed in Section 22"
CROSS_REF_REGEX = re.compile(
    r'(?P<verb>see|refer to|as detailed in|as stated in|except as stated in|modifies|modified by)?'
    r'\s*(Topic|Section|Clause)\s+(?P<num>\d+(?:\.\d+)*)',
    re.IGNORECASE
)

# ----- Helpers -----

def normalize_id(num_str: str) -> str:
    return num_str.strip().rstrip('.')

def appendix_id(letter: str) -> str:
    return letter.upper()

def infer_level(topic_id: str) -> int:
    return len(topic_id.split("."))

def numeric_tuple(topic_id: str):
    parts = topic_id.split(".")
    out = []
    for p in parts:
        if p.isdigit():
            out.append(int(p))
        else:
            if len(p) == 1 and p.isalpha():
                out.append(1000 + ord(p.upper()) - ord("A"))
            else:
                out.append(0)
    return tuple(out)

def compare_ids(a: str, b: str) -> int:
    ta = numeric_tuple(a)
    tb = numeric_tuple(b)
    if ta < tb:
        return -1
    if ta > tb:
        return 1
    return 0

# ----- Main parsing -----

def parse_document(path: str):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    topics: Dict[str, Topic] = {}
    orphans: List[OrphanBlock] = []
    issues: List[Issue] = []
    cross_refs_raw: List[Tuple[str, str, str, int]] = []

    current_topic_id: Optional[str] = None
    last_heading_line: Optional[int] = None
    issue_counter = 1
    orphan_counter = 1

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Try all heading patterns in order
        m_section = SECTION_REGEX.match(line)
        m_topic = TOPIC_REGEX.match(line)
        m_appendix = APPENDIX_REGEX.match(line)
        m_unn = UNNUMBERED_HEADING_REGEX.match(line)

        is_heading = False
        tid = None
        title = None

        if m_section:
            # SECTION X: Title -> ID "X"
            num = normalize_id(m_section.group("num"))
            title = m_section.group("title").strip()
            tid = num
            is_heading = True
        elif m_topic:
            num = normalize_id(m_topic.group("num"))
            title = m_topic.group("title").strip()
            tid = num
            is_heading = True
        elif m_appendix:
            letter = m_appendix.group("letter")
            title = m_appendix.group("title").strip()
            tid = appendix_id(letter)
            is_heading = True
        elif m_unn:
            tid = f"UN_{i+1}"
            title = stripped
            is_heading = True

        if is_heading:
            # Boundary ambiguity: two headings back-to-back
            if last_heading_line is not None and i == last_heading_line + 1:
                issues.append(
                    Issue(
                        issue_id=issue_counter,
                        issue_type="boundary_ambiguity",
                        location_line=i,
                        topic_context=current_topic_id,
                        evidence=f"Heading at line {last_heading_line} followed immediately by heading at line {i}",
                        detected_pattern="adjacent_headings_no_body",
                        proposed_resolution="Review whether these should be merged or separated.",
                        confidence=0.8
                    )
                )
                issue_counter += 1

            level = infer_level(tid)
            parent_id = None
            if topics:
                for prev_id in reversed(list(topics.keys())):
                    prev_level = topics[prev_id].level
                    if prev_level == level - 1:
                        parent_id = prev_id
                        break

            topic = Topic(
                id=tid,
                raw_heading=line.strip(),
                title=title,
                level=level,
                line_index=i,
                parent_id=parent_id,
                children=[],
                body_lines=[],
                references_out=[],
                references_in=[],
                ref_edges=[],
                status_flags=[]
            )
            topics[tid] = topic
            if parent_id:
                topics[parent_id].children.append(tid)

            current_topic_id = tid
            last_heading_line = i
            continue

        # Not a heading: body or orphan
        if stripped == "":
            continue

        if current_topic_id is None:
            orphan = OrphanBlock(
                block_id=f"orphan_{orphan_counter}",
                start_line=i,
                end_line=i,
                text_excerpt=stripped[:200],
                candidate_parents=[],
                confidence_scores=[]
            )
            orphans.append(orphan)
            orphan_counter += 1
        else:
            topics[current_topic_id].body_lines.append(i)

        # Cross-references
        for m2 in CROSS_REF_REGEX.finditer(line):
            verb = (m2.group("verb") or "").strip().lower()
            target_num = normalize_id(m2.group("num"))
            src = current_topic_id or "GLOBAL"

            relation_type = "cross_ref"
            if "modifies" in verb or "modified" in verb:
                relation_type = "modifies"
            else:
                if src != "GLOBAL":
                    cmp_val = compare_ids(src, target_num)
                    if cmp_val < 0:
                        relation_type = "forward_ref"
                    elif cmp_val > 0:
                        relation_type = "backward_ref"

            cross_refs_raw.append((src, target_num, relation_type, i))

    # Numbering gaps (missing children)
    first_level: Dict[str, List[str]] = {}
    for tid in topics.keys():
        root = tid.split(".")[0]
        if root.isdigit():
            first_level.setdefault(root, []).append(tid)

    for root, ids in first_level.items():
        direct_children = [tid for tid in ids if tid.count(".") == 1]
        nums = sorted(direct_children, key=lambda x: numeric_tuple(x))
        for a, b in zip(nums, nums[1:]):
            a_sub = int(a.split(".")[1])
            b_sub = int(b.split(".")[1])
            if b_sub > a_sub + 1:
                missing = [f"{root}.{k}" for k in range(a_sub + 1, b_sub)]
                for miss in missing:
                    issues.append(
                        Issue(
                            issue_id=issue_counter,
                            issue_type="missing_topic",
                            location_line=topics[root].line_index if root in topics else 0,
                            topic_context=root,
                            evidence=f"Found {a} then {b} but not {miss}",
                            detected_pattern=f"sequence_gap_{a}_{b}",
                            proposed_resolution=f"Flag {miss} as missing child of {root}; mark references as unresolved.",
                            confidence=0.95
                        )
                    )
                    issue_counter += 1

    # Cross-ref resolution (structural)
    for src, target, relation_type, line_idx in cross_refs_raw:
        if target in topics:
            if src in topics:
                topics[src].references_out.append(target)
                topics[src].ref_edges.append((target, relation_type))
            if target in topics:
                topics[target].references_in.append(src)
        else:
            issues.append(
                Issue(
                    issue_id=issue_counter,
                    issue_type="unresolved_reference",
                    location_line=line_idx,
                    topic_context=src,
                    evidence=f"{src} refers to {target} which is not defined",
                    detected_pattern="ref_to_missing_topic",
                    proposed_resolution=f"Create ghost node {target}; ask human to confirm or reassign.",
                    confidence=0.9
                )
            )
            issue_counter += 1

    # Long sections as possible boundary ambiguities
    MAX_BODY_LINES = 80
    for tid, t in topics.items():
        if len(t.body_lines) > MAX_BODY_LINES:
            issues.append(
                Issue(
                    issue_id=issue_counter,
                    issue_type="boundary_ambiguity",
                    location_line=t.line_index,
                    topic_context=tid,
                    evidence=f"Topic {tid} has long body ({len(t.body_lines)} lines).",
                    detected_pattern="long_body_may_contain_subtopics",
                    proposed_resolution="Check if implicit subtopics should be explicit headings.",
                    confidence=0.7
                )
            )
            issue_counter += 1

    return topics, orphans, issues, cross_refs_raw

if __name__ == "__main__":
    topics, orphans, issues, cross_refs = parse_document("input.txt")
    print("Topics:", len(topics))
    print("Sample Topic IDs:", list(topics.keys())[:10])
    print("Orphans:", len(orphans))
    print("Issues:", len(issues))
    print("Cross-refs:", len(cross_refs))
