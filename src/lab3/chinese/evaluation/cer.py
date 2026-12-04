"""Character error counts for corpus-level OCR evaluation."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence


TokenSequence = str | Sequence[str]


@dataclass(frozen=True, slots=True)
class CharacterErrorCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


@dataclass(frozen=True, slots=True)
class CorpusCER:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def percentage(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return 100.0 * self.errors / self.reference_length


def character_error_counts(reference: TokenSequence, hypothesis: TokenSequence) -> CharacterErrorCounts:
    """Return deterministic Levenshtein S/D/I counts after Unicode NFC."""
    ref = _tokens(reference)
    hyp = _tokens(hypothesis)
    rows, columns = len(ref) + 1, len(hyp) + 1
    distance = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        distance[i][0] = i
    for j in range(columns):
        distance[0][j] = j
    for i in range(1, rows):
        for j in range(1, columns):
            substitution_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            distance[i][j] = min(
                distance[i - 1][j - 1] + substitution_cost,
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
            )
    substitutions = deletions = insertions = 0
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and ref[i - 1] == hyp[j - 1] and distance[i][j] == distance[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i and j and distance[i][j] == distance[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return CharacterErrorCounts(substitutions, deletions, insertions, len(ref))


def corpus_cer(pairs: Iterable[tuple[TokenSequence, TokenSequence]]) -> CorpusCER:
    """Aggregate error counts before dividing by total reference characters."""
    substitutions = deletions = insertions = reference_length = 0
    for reference, hypothesis in pairs:
        counts = character_error_counts(reference, hypothesis)
        substitutions += counts.substitutions
        deletions += counts.deletions
        insertions += counts.insertions
        reference_length += counts.reference_length
    return CorpusCER(substitutions, deletions, insertions, reference_length)


def _tokens(value: TokenSequence) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(unicodedata.normalize("NFC", value))
    normalized = tuple(unicodedata.normalize("NFC", str(token)) for token in value)
    return normalized
