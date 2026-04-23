from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import re
from typing import Iterable

from vector_index import LocalVectorIndex


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT = ROOT / "data" / "ai_grid_product.md"


@dataclass(frozen=True)
class Chunk:
    id: str
    label: str
    text: str
    token_count: int


@dataclass(frozen=True)
class Source:
    id: str
    label: str
    score: float
    text: str


def estimate_tokens(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def parse_markdown_sections(markdown: str) -> list[Chunk]:
    sections: list[Chunk] = []
    current_label: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        if not current_label:
            return
        text = " ".join(line.strip() for line in current_lines if line.strip())
        if not text:
            return
        sections.append(
            Chunk(
                id=f"chunk-{len(sections) + 1:02d}",
                label=current_label,
                text=text,
                token_count=estimate_tokens(text),
            )
        )

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            current_label = line.removeprefix("## ").strip()
            current_lines = []
        elif current_label:
            current_lines.append(line)

    flush()
    return sections


def load_chunks(path: Path = DEFAULT_DOCUMENT) -> list[Chunk]:
    return parse_markdown_sections(path.read_text(encoding="utf-8"))


class LocalRAG:
    def __init__(self, chunks: Iterable[Chunk]):
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("At least one chunk is required.")
        self.index = LocalVectorIndex(
            [f"{chunk.label}. {chunk.text}" for chunk in self.chunks]
        )

    @classmethod
    def from_file(cls, path: Path = DEFAULT_DOCUMENT) -> "LocalRAG":
        return cls(load_chunks(path))

    def retrieve(self, query: str, top_k: int = 3) -> list[Source]:
        sources = []
        for hit in self.index.search(query, top_k=top_k):
            chunk = self.chunks[hit.index]
            sources.append(
                Source(
                    id=chunk.id,
                    label=chunk.label,
                    score=hit.score,
                    text=chunk.text,
                )
            )
        return sources

    def answer(self, query: str, top_k: int = 3) -> dict:
        sources = self.retrieve(query, top_k=top_k)
        if not sources or sources[0].score <= 0:
            return {
                "answer": (
                    "I could not find a grounded answer in the job description. "
                    "Try asking about edge AI, Cisco AI Grid with NVIDIA, security, IoT, or use cases."
                ),
                "sources": [asdict(source) for source in sources],
            }

        answer_sentences = select_grounded_sentences(query, sources)
        answer = " ".join(answer_sentences)
        cited = ", ".join(f"{source.label}" for source in sources if source.score > 0)
        if cited:
            answer = f"{answer} Source sections: {cited}."
        return {
            "answer": answer,
            "sources": [asdict(source) for source in sources],
        }


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def select_grounded_sentences(query: str, sources: list[Source], limit: int = 4) -> list[str]:
    candidates: list[tuple[float, str]] = []
    terms = {
        term.lower()
        for term in re.findall(r"\b[a-zA-Z][a-zA-Z0-9'-]{2,}\b", query)
        if term.lower() not in {"what", "which", "does", "this", "that", "with", "from", "role"}
    }
    for source in sources:
        for sentence in split_sentences(source.text):
            lowered = sentence.lower()
            overlap = sum(1 for term in terms if term in lowered)
            candidates.append((overlap + source.score, sentence))

    ranked = [sentence for _, sentence in sorted(candidates, reverse=True)]
    unique: list[str] = []
    for sentence in ranked:
        if sentence not in unique:
            unique.append(sentence)
        if len(unique) >= limit:
            break
    return unique or [sources[0].text]


def chunks_as_dicts(chunks: Iterable[Chunk]) -> list[dict]:
    return [asdict(chunk) for chunk in chunks]
