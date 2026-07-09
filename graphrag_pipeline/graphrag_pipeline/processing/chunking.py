"""
chunking.py
-----------
A dependency-free re-implementation of LangChain's
`RecursiveCharacterTextSplitter` strategy: it tries a prioritized list of
separators (paragraph -> sentence -> word -> char) so chunks break on the
most "natural" boundary that fits within chunk_size, with a sliding overlap
to preserve context across chunk boundaries (important for entity linking).
"""

from dataclasses import dataclass
from typing import List

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int


class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50,
                 separators: List[str] = None):
        assert chunk_overlap < chunk_size, "overlap must be smaller than chunk_size"
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS

    def _greedy_merge(self, pieces: List[str], joiner: str) -> List[str]:
        """Size-aware merge: pack consecutive small pieces into a chunk
        that stays <= chunk_size, instead of blindly rejoining everything."""
        merged, current = [], ""
        for p in pieces:
            candidate = (current + joiner + p) if current else p
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                # piece itself may still be too large; leave as-is here,
                # caller will recurse into it with a finer separator.
                current = p
        if current:
            merged.append(current)
        return merged

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            # No finer separator left (character level) -> hard-slice.
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        sep, remaining_seps = separators[0], separators[1:]
        splits = text.split(sep) if sep else list(text)

        # First pack whatever fits together at this granularity.
        packed = self._greedy_merge(splits, sep)

        final_chunks = []
        for piece in packed:
            if len(piece) <= self.chunk_size:
                final_chunks.append(piece)
            else:
                # Still too big -> recurse with the next, finer separator.
                final_chunks.extend(self._split_text(piece, remaining_seps))
        return [c for c in final_chunks if c.strip()]

    def _merge_with_overlap(self, pieces: List[str]) -> List[str]:
        """Greedily merges small pieces up to chunk_size, then applies overlap."""
        merged = []
        current = ""
        for piece in pieces:
            candidate = (current + " " + piece).strip() if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = piece
        if current:
            merged.append(current)

        if self.chunk_overlap == 0 or len(merged) <= 1:
            return merged

        overlapped = [merged[0]]
        for i in range(1, len(merged)):
            tail = overlapped[-1][-self.chunk_overlap:]
            overlapped.append((tail + " " + merged[i]).strip())
        return overlapped

    def split(self, doc_id: str, text: str) -> List[Chunk]:
        raw_pieces = self._split_text(text, self.separators)
        merged = self._merge_with_overlap(raw_pieces)
        return [
            Chunk(chunk_id=f"{doc_id}::chunk_{i}", doc_id=doc_id, text=t, chunk_index=i)
            for i, t in enumerate(merged)
        ]


if __name__ == "__main__":
    sample = ("Project Alpha is led by Alice Chen and uses technology Kubernetes. "
              "Project Alpha is funded by Department of Finance. Alice Chen reports "
              "directly to the Department of R&D on Project Alpha matters.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=15)
    for c in splitter.split("doc_test", sample):
        print(c.chunk_id, "->", repr(c.text))
