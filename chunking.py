"""Different chunking strategies for document processing."""
from typing import List, Dict, Tuple
from pathlib import Path
import os
import re

from llama_index.core import SimpleDirectoryReader, Document, Settings
from llama_index.core.node_parser import (
    SimpleNodeParser,
    SemanticSplitterNodeParser,
    SentenceSplitter,
)
from llama_index.core.schema import TextNode
from llama_index.llms.openai import OpenAI
import config
from deepseek_llm import DeepSeekLLM


def _line_is_page_header(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("["):
        return False
    if re.match(r'^(section|chapter|table|fig\.?|figure|appendix|answers)\b', stripped, re.IGNORECASE):
        return True
    if re.match(r'^SECTION\s+[A-Z0-9\.\-]+', stripped):
        return True
    if re.match(r'^CHAPTER\s+\d+', stripped, re.IGNORECASE):
        return True
    if re.match(r'^[A-Z][A-Z\s\-]{3,}$', stripped) and len(stripped) <= 80:
        return True
    return False

def load_documents(books_folder: str) -> List[Document]:
    """Load PDF documents from the books folder."""
    print(f"Loading documents from {books_folder}...")
    reader = SimpleDirectoryReader(
        input_dir=books_folder,
        required_exts=[".pdf"],
        recursive=True
    )
    documents = reader.load_data()
    print(f"Loaded {len(documents)} documents")
    return documents


def naive_chunking(documents: List[Document]) -> List:
    """
    Naive chunking: Fixed-size character chunks with overlap.
    Fast and straightforward but ignores sentence boundaries.
    """
    print("Applying naive (character-based) chunking strategy...")
    chunk_size = max(1, int(config.NAIVE_CHAR_CHUNK_SIZE))
    chunk_overlap = max(0, int(config.NAIVE_CHAR_CHUNK_OVERLAP))
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size - 1)

    nodes: List[TextNode] = []
    for doc in documents:
        text = doc.text or ""
        if not text:
            continue
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk_text = text[start:end]
            if chunk_text.strip():
                node = TextNode(text=chunk_text, metadata=doc.metadata)
                nodes.append(node)
            if end >= text_len:
                break
            start = end - chunk_overlap

    print(f"Created {len(nodes)} chunks")
    return nodes


def semantic_chunking(documents: List[Document], embed_model) -> List:
    """
    Semantic chunking: Uses embeddings to split at semantic boundaries.
    Groups related content together based on meaning.
    """
    print("Applying semantic chunking strategy...")
    parser = SemanticSplitterNodeParser(
        buffer_size=config.SEMANTIC_BUFFER_SIZE,
        embed_model=embed_model,
        breakpoint_percentile_threshold=95
    )
    nodes = parser.get_nodes_from_documents(documents)
    print(f"Created {len(nodes)} chunks")
    return nodes


def paragraph_chunking(documents: List[Document]) -> List:
    """
    Paragraph-based chunking: Splits on paragraph boundaries.
    Preserves natural document structure and semantic units.
    Fast and respects logical content divisions.
    """
    print("Applying paragraph-based chunking strategy...")
    parser = SentenceSplitter(
        chunk_size=config.PARAGRAPH_CHUNK_SIZE,
        chunk_overlap=config.PARAGRAPH_CHUNK_OVERLAP,
        paragraph_separator="\n\n",  # Split on paragraph breaks
    )
    nodes = parser.get_nodes_from_documents(documents)
    print(f"Created {len(nodes)} chunks")
    return nodes


def _extract_keywords(text: str, max_terms: int = 8) -> List[str]:
    """Extract simple keyword list from text for lightweight context."""
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "into", "over",
        "under", "between", "about", "after", "before", "while", "where",
        "when", "which", "who", "whom", "whose", "what", "why", "how",
        "is", "are", "was", "were", "be", "been", "being", "do", "does",
        "did", "done", "has", "have", "had", "having", "can", "could",
        "may", "might", "must", "shall", "should", "will", "would",
        "a", "an", "as", "at", "by", "in", "of", "on", "or", "to", "up",
        "not", "no", "yes", "if", "then", "than", "it", "its", "their",
        "these", "those", "they", "them", "he", "she", "his", "her",
        "patient", "patients", "disease", "clinical", "symptoms", "signs",
        "treatment", "diagnosis", "management"
    }

    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    counts = {}
    for word in words:
        if word in stopwords:
            continue
        counts[word] = counts.get(word, 0) + 1

    ranked = sorted(counts.items(), key=lambda x: (-x[1], -len(x[0]), x[0]))
    return [term for term, _ in ranked[:max_terms]]


def _find_heading_in_text(text: str) -> str:
    """Return a likely heading line if present in the text, else empty string."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r'^(section|chapter|table|fig\.?|figure|appendix)\b', stripped, re.IGNORECASE):
            return stripped
        letters = [c for c in stripped if c.isalpha()]
        if len(letters) >= 6:
            upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if upper_ratio >= 0.7 and len(stripped) <= 80:
                return stripped
    return ""


def context_enriched_chunking(documents: List[Document], llm=None) -> List:
    """
    Context-enriched chunking: Uses LLM to add contextual information to each chunk.
    Each chunk is enriched with document-level context explaining what the document
    is about and how this chunk fits into the overall content.

    This improves retrieval accuracy by providing more context, but requires LLM API calls.
    """
    print("Applying context-enriched chunking strategy...")

    # Initialize LLM if not provided
    if llm is None:
        if config.LLM_TYPE == "deepseek":
            llm = DeepSeekLLM(
                model=config.LLM_MODEL,
                temperature=0.0,
                api_key=config.DEEPSEEK_API_KEY,
                api_base=config.DEEPSEEK_BASE_URL
            )
        elif config.LLM_TYPE == "openrouter":
            llm = OpenAI(
                model=config.LLM_MODEL,
                temperature=0.0,
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.OPENROUTER_BASE_URL
            )
        else:
            os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY
            llm = OpenAI(model=config.LLM_MODEL, temperature=0.0)

    # First, create base chunks using paragraph-aware splitting
    parser = SentenceSplitter(
        chunk_size=config.CONTEXT_ENRICHED_CHUNK_SIZE,
        chunk_overlap=config.CONTEXT_ENRICHED_CHUNK_OVERLAP,
        paragraph_separator="\n\n",
    )
    base_nodes = parser.get_nodes_from_documents(documents)

    print(f"Created {len(base_nodes)} base chunks, now enriching with context...")

    # Process each document separately to maintain document context
    enriched_nodes = []
    current_doc_id = None
    doc_context = ""
    current_heading = ""

    from tqdm import tqdm
    for node in tqdm(base_nodes, desc="Enriching chunks"):
        # Check if we're processing a new document
        if node.ref_doc_id != current_doc_id:
            current_doc_id = node.ref_doc_id

            # Get the source document
            source_doc = None
            for doc in documents:
                if doc.doc_id == current_doc_id:
                    source_doc = doc
                    break

            if source_doc:
                # Generate document-level context summary
                doc_text_preview = source_doc.text[:2000]  # First 2000 chars
                context_prompt = f"""Provide a brief 2-3 sentence summary of what this medical text is about:

{doc_text_preview}

Summary:"""
                response = llm.complete(context_prompt)
                doc_context = response.text.strip()
                print(f"\nDocument context: {doc_context}")
                current_heading = ""

        # Detect or carry forward section heading hints
        heading = _find_heading_in_text(node.text[:300])
        if heading:
            current_heading = heading

        if config.CONTEXT_ENRICHED_CONTEXT_METHOD == "llm":
            chunk_context_prompt = f"""Document summary: {doc_context}

Chunk (excerpt):
{node.text[:config.CONTEXT_ENRICHED_LLM_CHUNK_CHARS]}

Write 1-2 sentences that capture the specific medical topics, entities, and purpose of this chunk.
Avoid generic phrasing and do not repeat the document summary."""
            chunk_context_response = llm.complete(chunk_context_prompt)
            chunk_context = chunk_context_response.text.strip()
        else:
            keywords = _extract_keywords(node.text, max_terms=config.CONTEXT_ENRICHED_KEYWORDS)
            chunk_context = "Key topics: " + (", ".join(keywords) if keywords else "general clinical content")

        # Create new node with enriched text
        heading_line = f"[Section Heading: {current_heading}]\n" if current_heading else ""
        enriched_text = (
            f"[Document Context: {doc_context}]\n"
            f"{heading_line}"
            f"[Chunk Context: {chunk_context}]\n\n{node.text}"
        )
        node.text = enriched_text
        enriched_nodes.append(node)

    print(f"Context enrichment complete. Created {len(enriched_nodes)} enriched chunks")
    return enriched_nodes


def get_chunking_strategy(strategy_name: str, documents: List[Document], embed_model=None, llm=None) -> List:
    """Get chunks using the specified strategy."""
    if strategy_name == "naive":
        return naive_chunking(documents)
    elif strategy_name == "semantic":
        if embed_model is None:
            raise ValueError("Embedding model required for semantic chunking")
        return semantic_chunking(documents, embed_model)
    elif strategy_name == "paragraph":
        return paragraph_chunking(documents)
    elif strategy_name == "context_enriched":
        return context_enriched_chunking(documents, llm)
    elif strategy_name == "structure_aware":
        from structure_chunking import structure_aware_chunking
        return structure_aware_chunking(documents)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy_name}")
