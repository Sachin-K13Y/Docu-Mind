"""
ingestion.py — Multi-format document ingestion pipeline

Supported formats:
  ✅ PDF      — PyMuPDF (existing)
  ✅ DOCX     — python-docx
  ✅ HTML     — BeautifulSoup4
  ✅ Code     — .py, .js, .ts, .java, .cpp, .c, .go, .rs, .md (raw + syntax chunks)
  ✅ TXT/MD   — plain text

Pipeline for all formats:
  bytes + filename  →  text extraction  →  chunking  →  embeddings  →  ChromaDB
"""

import uuid
import logging
import io
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from rag.embeddings import get_embeddings
from rag.vectorstore import add_chunks

logger = logging.getLogger(__name__)

# File format dispatch table
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc",
    ".html", ".htm",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c",
    ".go", ".rs", ".rb", ".php", ".cs", ".swift", ".kt",
    ".txt", ".md", ".markdown",
}

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c",
    ".go", ".rs", ".rb", ".php", ".cs", ".swift", ".kt",
}


# ─── Text Extraction ──────────────────────────────────────────────────────────

def extract_pages(pdf_bytes: bytes) -> list[dict]:
    """PDF → list of {page_num, text} dicts. (Original function preserved)"""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({"page_num": page_num + 1, "text": text})
    doc.close()
    return pages


def extract_docx(file_bytes: bytes) -> list[dict]:
    """DOCX → list of {page_num (section), text} dicts."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required for DOCX support: pip install python-docx")

    doc = Document(io.BytesIO(file_bytes))
    pages = []
    current_section: list[str] = []
    section_num = 1

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        # Treat heading styles as section boundaries
        if para.style.name.startswith("Heading") and current_section:
            pages.append({"page_num": section_num, "text": " ".join(current_section)})
            section_num += 1
            current_section = [text]
        else:
            current_section.append(text)

        # Also chunk tables
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            pages.append({"page_num": section_num, "text": "\n".join(rows)})
            section_num += 1

    if current_section:
        pages.append({"page_num": section_num, "text": " ".join(current_section)})

    return pages


def extract_html(file_bytes: bytes) -> list[dict]:
    """HTML → list of {page_num (section), text} dicts (strips all tags)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("beautifulsoup4 is required for HTML support: pip install beautifulsoup4")

    soup = BeautifulSoup(file_bytes.decode("utf-8", errors="replace"), "html.parser")

    # Remove script/style/nav elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    pages = []
    section_num = 1

    # Use heading tags as section boundaries
    headings = soup.find_all(["h1", "h2", "h3"])
    if headings:
        for i, heading in enumerate(headings):
            # Collect text until next heading
            section_texts = [heading.get_text(strip=True)]
            sibling = heading.next_sibling
            while sibling and (not hasattr(sibling, "name") or sibling.name not in ["h1", "h2", "h3"]):
                text = sibling.get_text(strip=True) if hasattr(sibling, "get_text") else str(sibling).strip()
                if text:
                    section_texts.append(text)
                sibling = sibling.next_sibling
            combined = " ".join(section_texts)
            if combined.strip():
                pages.append({"page_num": section_num, "text": combined})
                section_num += 1
    else:
        # Fallback: extract all text, split into chunks by paragraph
        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]
        if paragraphs:
            # Group paragraphs into sections of ~5 each
            for i in range(0, len(paragraphs), 5):
                group = " ".join(paragraphs[i:i+5])
                pages.append({"page_num": section_num, "text": group})
                section_num += 1
        else:
            # Last resort: all text
            all_text = soup.get_text(separator=" ", strip=True)
            if all_text:
                pages.append({"page_num": 1, "text": all_text})

    return pages


def extract_code(file_bytes: bytes, extension: str) -> list[dict]:
    """
    Code file → list of {page_num (block), text} dicts.
    Chunks by: class/function/top-level block boundaries.
    Falls back to fixed-line chunking.
    """
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.split("\n")

    if not lines:
        return [{"page_num": 1, "text": text}]

    pages = []
    section_num = 1

    # Python: split on def/class at column 0
    if extension == ".py":
        block_pattern = re.compile(r"^(class |def |async def )")
    # JS/TS: split on function/class/export
    elif extension in {".js", ".ts", ".jsx", ".tsx"}:
        block_pattern = re.compile(r"^(function |class |export |const .+ = \(|async function )")
    # Java/C#/Swift/Kotlin: split on class/method
    elif extension in {".java", ".cs", ".swift", ".kt"}:
        block_pattern = re.compile(r"^\s*(public|private|protected|class|interface|enum|func|fun )")
    else:
        block_pattern = None

    if block_pattern:
        current_block: list[str] = []
        for line in lines:
            if block_pattern.match(line) and current_block:
                pages.append({"page_num": section_num, "text": "\n".join(current_block)})
                section_num += 1
                current_block = [line]
            else:
                current_block.append(line)
        if current_block:
            pages.append({"page_num": section_num, "text": "\n".join(current_block)})
    else:
        # Fixed 80-line chunks with 10-line overlap
        chunk_size, overlap = 80, 10
        for i in range(0, len(lines), chunk_size - overlap):
            chunk_lines = lines[i:i + chunk_size]
            if chunk_lines:
                pages.append({"page_num": section_num, "text": "\n".join(chunk_lines)})
                section_num += 1

    # Ensure we have at least one page
    if not pages:
        pages = [{"page_num": 1, "text": text}]

    return pages


def extract_text_file(file_bytes: bytes) -> list[dict]:
    """Plain text / Markdown → split by paragraphs."""
    text = file_bytes.decode("utf-8", errors="replace")
    # Split on double newlines (paragraph boundaries)
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

    if not paragraphs:
        return [{"page_num": 1, "text": text}]

    pages = []
    # Group paragraphs into sections of ~3 each
    for i in range(0, len(paragraphs), 3):
        group = "\n\n".join(paragraphs[i:i+3])
        pages.append({"page_num": i // 3 + 1, "text": group})

    return pages


def extract_content(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Auto-detect format by extension and extract pages/sections.

    Returns:
        list of {page_num: int, text: str} dicts
    """
    ext = Path(filename).suffix.lower()
    logger.info(f"Extracting content: {filename} (extension: {ext})")

    if ext == ".pdf":
        return extract_pages(file_bytes)
    elif ext in {".docx", ".doc"}:
        return extract_docx(file_bytes)
    elif ext in {".html", ".htm"}:
        return extract_html(file_bytes)
    elif ext in CODE_EXTENSIONS:
        return extract_code(file_bytes, ext)
    elif ext in {".txt", ".md", ".markdown"}:
        return extract_text_file(file_bytes)
    else:
        logger.warning(f"Unknown extension {ext}, trying as plain text")
        return extract_text_file(file_bytes)


# ─── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """
    Split text into overlapping word-level chunks.
    - chunk_size : target words per chunk
    - overlap    : words shared between consecutive chunks (preserves context)
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap  # slide forward

    return chunks


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_document(file_bytes: bytes, filename: str) -> tuple[str, int]:
    """
    Universal ingestion pipeline:
      file bytes  →  format detection  →  text extraction  →
      chunking  →  embeddings  →  ChromaDB

    Supports: PDF, DOCX, HTML, code files, TXT, MD

    Returns:
        doc_id      : unique ID for this document
        chunk_count : total number of chunks stored
    """
    doc_id = str(uuid.uuid4())
    logger.info(f"Processing document: {filename} (doc_id: {doc_id})")

    pages = extract_content(file_bytes, filename)
    logger.info(f"Extracted {len(pages)} pages/sections from {filename}")

    if not pages:
        raise ValueError(f"Could not extract any text from {filename}.")

    all_texts: list[str] = []
    all_metadata: list[dict] = []

    ext = Path(filename).suffix.lower()
    file_type = (
        "code" if ext in CODE_EXTENSIONS
        else "pdf" if ext == ".pdf"
        else ext.lstrip(".")
    )

    for page in pages:
        chunks = chunk_text(page["text"])
        logger.debug(f"Section {page['page_num']}: {len(chunks)} chunks")
        for idx, chunk in enumerate(chunks):
            all_texts.append(chunk)
            all_metadata.append({
                "doc_id": doc_id,
                "filename": filename,
                "page_num": page["page_num"],
                "chunk_index": idx,
                "file_type": file_type,
            })

    logger.info(f"Total chunks created: {len(all_texts)}")

    logger.info(f"Computing embeddings for {len(all_texts)} chunks...")
    embeddings = get_embeddings(all_texts)
    logger.info(f"Embeddings computed. Shape: ({len(embeddings)}, {len(embeddings[0]) if embeddings else 0})")

    logger.info(f"Storing {len(all_texts)} chunks in ChromaDB...")
    add_chunks(all_texts, embeddings, all_metadata, doc_id, filename)
    logger.info(f"Successfully stored document {doc_id}")

    return doc_id, len(all_texts)


# Backward-compatible alias for PDF-only callers
def process_pdf(pdf_bytes: bytes, filename: str) -> tuple[str, int]:
    """Legacy alias — delegates to process_document."""
    return process_document(pdf_bytes, filename)
