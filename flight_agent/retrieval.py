"""Fare-rule retrieval over the markdown policy documents (BM25, no dependencies).

Each `## ` section is one chunk, tagged with the fare classes it applies to.
The search filters by fare class first (metadata filter), then ranks by BM25.
Every result has a citable `source` id like `baggage.md#checked-bags-for-flex-fares`.

Lexical retrieval is the right first step for a small, well-written policy set:
it is deterministic, easy to debug and needs no index service. Its weakness is
vocabulary mismatch ("luggage" vs "bag"); the synonym map covers the common
ones. If the corpus grows, swap in embeddings or hybrid search behind the same
`search()` method and keep the retrieval eval cases.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional

POLICIES_DIR = Path(__file__).parent / "policies"

_STOP = set("a an and are can do does for from how i if in is it its my of on or the to what when with you your me be".split())
_SYNONYMS = {
    "luggage": "bag", "baggage": "bag", "suitcase": "bag", "suitcases": "bag", "bags": "bag",
    "cancellation": "cancel", "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
    "refundable": "refund", "refunds": "refund", "refunded": "refund", "money": "refund",
    "change": "chang", "changes": "chang", "changed": "chang", "changing": "chang", "modify": "chang",
    "kg": "kg", "weight": "kg", "heavy": "overweight",
}


def _norm(word: str) -> str:
    if word in _SYNONYMS:
        return _SYNONYMS[word]
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> List[str]:
    return [_norm(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str
    fare_classes: FrozenSet[str]


def load_chunks(directory: Path = POLICIES_DIR) -> List[Chunk]:
    chunks = []
    for path in sorted(directory.glob("*.md")):
        for section in re.split(r"(?m)^## ", path.read_text())[1:]:
            heading, _, body = section.partition("\n")
            lines = [l for l in body.strip().splitlines() if l.strip()]
            applies = {"any"}
            if lines and lines[0].lower().startswith("applies to:"):
                applies = {s.strip().lower() for s in lines[0].split(":", 1)[1].split(",")}
                lines = lines[1:]
            anchor = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
            chunks.append(Chunk(f"{path.name}#{anchor}", heading.strip(), " ".join(lines), frozenset(applies)))
    return chunks


class PolicyRetriever:
    FARE_SPECIFIC_BOOST = 1.5

    def __init__(self, chunks: Optional[List[Chunk]] = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        # Heading tokens count twice: headings are short and precise.
        self._docs = [tokenize(c.heading) * 2 + tokenize(c.text) for c in self.chunks]
        self._tf = [Counter(d) for d in self._docs]
        self._avgdl = sum(map(len, self._docs)) / max(len(self._docs), 1)
        df: Dict[str, int] = Counter(t for d in self._docs for t in set(d))
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, q: List[str], i: int) -> float:
        tf, dl, s = self._tf[i], len(self._docs[i]), 0.0
        for t in q:
            if t in tf:
                s += self._idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
        return s

    def search(self, query: str, fare_class: Optional[str] = None, k: int = 3) -> List[dict]:
        q = tokenize(query)
        scored = []
        for i, c in enumerate(self.chunks):
            if fare_class and fare_class != "any" and not ({"any", fare_class} & c.fare_classes):
                continue
            s = self._score(q, i)
            if s > 0 and fare_class in c.fare_classes:
                s *= self.FARE_SPECIFIC_BOOST  # a rule written for this fare beats a generic one
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return [{"source": c.source, "heading": c.heading, "applies_to": sorted(c.fare_classes),
                 "text": c.text, "score": round(s, 3)} for s, c in scored[:k]]
