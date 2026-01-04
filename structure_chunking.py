"""Structure-aware chunking strategy for medical PDFs."""
from typing import List, Optional, Tuple, Dict, Callable
import re

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

import config


_HEADING_MAX_WORDS = 14
_HEADING_MAX_LEN = 120


def _normalize_heading(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip())


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > _HEADING_MAX_LEN:
        return False
    if stripped.endswith('.') and len(stripped.split()) > 3:
        return False
    if re.match(r'^\s*[\-\*\u2022]\s+', line):
        return False
    word_count = len(stripped.split())
    if word_count > _HEADING_MAX_WORDS:
        return False
    return True


def _detect_heading(line: str) -> Optional[Tuple[str, str]]:
    """Detect chapter/section/subsection headings."""
    stripped = _normalize_heading(line)
    if not _looks_like_heading(stripped):
        return None

    if re.match(r'^(chapter|chap\.?)\s+\d+', stripped, re.IGNORECASE):
        return ("chapter", stripped)
    if re.match(r'^(part|unit)\s+\w+', stripped, re.IGNORECASE):
        return ("chapter", stripped)
    if re.match(r'^(section|sec\.?)\s+[A-Z0-9]+', stripped, re.IGNORECASE):
        return ("section", stripped)

    if re.match(r'^\d+(\.\d+){2,}\s+\S+', stripped):
        return ("subsection", stripped)
    if re.match(r'^\d+(\.\d+)\s+\S+', stripped):
        return ("section", stripped)

    letters = [c for c in stripped if c.isalpha()]
    if len(letters) >= 6:
        upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        if upper_ratio >= 0.75 and len(stripped) <= 80:
            return ("subsection", stripped)

    if stripped == stripped.title() and len(stripped.split()) >= 2:
        return ("subsection", stripped)

    return None


def _split_into_subsections(text: str) -> List[Dict[str, str]]:
    """Split raw text into subsection-scoped blocks with structure metadata."""
    lines = text.splitlines()
    current = {"chapter": "", "section": "", "subsection": ""}
    buffer: List[str] = []
    subsections: List[Dict[str, str]] = []

    def flush_buffer():
        if not buffer:
            return
        chunk_text = "\n".join(buffer).strip()
        buffer.clear()
        if not chunk_text:
            return
        subsection_title = (
            current["subsection"]
            or current["section"]
            or current["chapter"]
            or "Document Introduction"
        )
        subsections.append(
            {
                "chapter": current["chapter"],
                "section": current["section"],
                "subsection": subsection_title,
                "text": chunk_text,
            }
        )

    for line in lines:
        heading = _detect_heading(line)
        if heading:
            flush_buffer()
            level, title = heading
            if level == "chapter":
                current["chapter"] = title
                current["section"] = ""
                current["subsection"] = ""
            elif level == "section":
                current["section"] = title
                current["subsection"] = ""
            else:
                current["subsection"] = title
            continue
        buffer.append(line)

    flush_buffer()

    if not subsections and text.strip():
        subsections.append(
            {
                "chapter": "",
                "section": "",
                "subsection": "Document Introduction",
                "text": text.strip(),
            }
        )

    return subsections


def structure_aware_chunking(
    documents: List[Document],
    cleaner: Optional[Callable[[str], str]] = None
) -> List[TextNode]:
    """
    Structure-aware chunking that preserves chapter/section/subsection boundaries.

    Each chunk is derived from a single subsection. If a subsection is too long,
    it is split into multiple chunks while retaining the same structural metadata.
    """
    print("Applying structure-aware chunking strategy...")

    parser = SentenceSplitter(
        chunk_size=config.STRUCTURE_AWARE_CHUNK_SIZE,
        chunk_overlap=config.STRUCTURE_AWARE_CHUNK_OVERLAP,
        paragraph_separator="\n\n",
    )

    all_nodes: List[TextNode] = []

    for doc in documents:
        subsections = _split_into_subsections(doc.text)

        for subsection in subsections:
            subsection_text = subsection["text"].strip()
            if not subsection_text:
                continue
            if cleaner is not None:
                subsection_text = cleaner(subsection_text)
                if not subsection_text:
                    continue

            sub_doc = Document(text=subsection_text, metadata=doc.metadata)
            sub_nodes = parser.get_nodes_from_documents([sub_doc])

            prefix_lines = []
            if subsection["chapter"]:
                prefix_lines.append(f"[Chapter] {subsection['chapter']}")
            if subsection["section"]:
                prefix_lines.append(f"[Section] {subsection['section']}")
            if subsection["subsection"]:
                prefix_lines.append(f"[Subsection] {subsection['subsection']}")
            prefix = "\n".join(prefix_lines)

            for node in sub_nodes:
                if prefix:
                    node.text = f"{prefix}\n\n{node.text}"
                node.metadata['chunk_type'] = 'structure_aware'
                node.metadata['chapter'] = subsection["chapter"]
                node.metadata['section'] = subsection["section"]
                node.metadata['subsection'] = subsection["subsection"]
                node.excluded_embed_metadata_keys = ['chunk_type', 'chapter', 'section', 'subsection']
                node.excluded_llm_metadata_keys = ['chunk_type', 'chapter', 'section', 'subsection']
                all_nodes.append(node)

    print(f"Created {len(all_nodes)} chunks using structure-aware chunking")
    return all_nodes
