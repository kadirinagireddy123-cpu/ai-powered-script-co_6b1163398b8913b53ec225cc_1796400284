"""Parse JSON, PDF, Word (.docx), and plain-text scripts into validated ScriptScene objects."""

import io
import re
from pathlib import Path
from typing import List

from rag_engine.indexer import load_and_validate_script
from rag_engine.schemas import ScriptScene

SCENE_HEADING_RE = re.compile(
    r"^(?:(?:INT\.|EXT\.|INT\./EXT\.|I/E\.)[^\n]*|SCENE\s+\d+[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
EPISODE_RE = re.compile(r"\bEPISODE\s+(\d+)\b", re.IGNORECASE)
DAY_RE = re.compile(r"\bDAY\s+(\d+)\b", re.IGNORECASE)
SPEAKER_LINE_RE = re.compile(r"^([A-Z][A-Z0-9 ._-]{1,28}):\s*(.+)$")


def extract_text_from_bytes(raw_bytes: bytes, filename: str) -> str:
    """Extract plain text from PDF, DOCX, or text-based files."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            import fitz  # PyMuPDF fallback if installed locally

            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            return "\n".join(page.get_text("text") for page in doc)

        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(raw_bytes))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)

    return raw_bytes.decode("utf-8", errors="replace")


def text_to_scenes(raw_text: str) -> List[ScriptScene]:
    """Convert raw script/document text into a list of validated ScriptScene objects."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Uploaded document contains no readable text.")

    matches = list(SCENE_HEADING_RE.finditer(cleaned))
    chunks: List[tuple[str, str]] = []

    if matches:
        for idx, m in enumerate(matches):
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            heading = m.group(0).strip()
            body = cleaned[start:end].strip() or heading
            chunks.append((heading, body))
    else:
        # Fallback: split generic documents (Word/PDF/TXT) into ~1200-char sections
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        current_buf: List[str] = []
        current_len = 0
        section_idx = 1
        for para in paragraphs:
            current_buf.append(para)
            current_len += len(para)
            if current_len >= 1200:
                chunks.append((f"DOCUMENT SECTION {section_idx}", "\n".join(current_buf)))
                section_idx += 1
                current_buf = []
                current_len = 0
        if current_buf:
            chunks.append((f"DOCUMENT SECTION {section_idx}", "\n".join(current_buf)))

    scenes: List[ScriptScene] = []
    current_episode = 1
    scene_counter_in_ep = 0

    for heading, body in chunks:
        ep_match = EPISODE_RE.search(heading) or EPISODE_RE.search(body[:200])
        if ep_match:
            new_ep = max(1, int(ep_match.group(1)))
            if new_ep != current_episode:
                current_episode = new_ep
                scene_counter_in_ep = 0

        scene_counter_in_ep += 1
        day_match = DAY_RE.search(heading) or DAY_RE.search(body[:200])
        timeline_day = max(1, int(day_match.group(1))) if day_match else 1

        characters: List[str] = []
        dialogue_lines: List[str] = []
        desc_lines: List[str] = []

        for line in body.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            sp = SPEAKER_LINE_RE.match(stripped)
            if sp:
                char_name = sp.group(1).strip().title()
                if char_name not in characters:
                    characters.append(char_name)
                dialogue_lines.append(stripped)
            else:
                desc_lines.append(stripped)

        description = " ".join(desc_lines).strip() or body[:500].strip()
        dialogue = " ".join(dialogue_lines).strip()

        scenes.append(
            ScriptScene(
                episode=current_episode,
                scene=scene_counter_in_ep,
                timeline_day=timeline_day,
                location=heading[:200],
                characters=characters,
                dialogue=dialogue,
                description=description,
            )
        )

    return scenes


def parse_uploaded_script(raw_bytes: bytes, filename: str) -> List[ScriptScene]:
    """Parse any uploaded script file (.json, .pdf, .docx, .txt, etc.) into ScriptScene list."""
    ext = Path(filename).suffix.lower()
    if ext == ".json":
        return load_and_validate_script(raw_bytes)

    raw_text = extract_text_from_bytes(raw_bytes, filename)
    return text_to_scenes(raw_text)
