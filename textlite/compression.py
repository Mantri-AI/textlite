from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Protocol, Sequence

if TYPE_CHECKING:
    from .types import Embedder


class _TokenCounter(Protocol):
    def count_tokens(self, text: str) -> int: ...



def _prepare_candidates(
    paragraphs: Sequence[str],
    *,
    paragraph_summary_max_sentences: int,
    long_paragraph_token_threshold: int,
    embedder: Embedder | None,
    token_counter: _TokenCounter,
) -> List[str]:
    from .summarization import summarize_text
    from .utils import flatten_paragraphs

    candidates: List[str] = []
    for paragraph in flatten_paragraphs(paragraphs):
        tokens = token_counter.count_tokens(paragraph)
        if tokens > long_paragraph_token_threshold:
            candidates.append(
                summarize_text(
                    paragraph,
                    max_sentences=paragraph_summary_max_sentences,
                    max_tokens=max(long_paragraph_token_threshold // 2, 1),
                    embedder=embedder,
                    token_counter=token_counter,
                )
            )
        else:
            candidates.append(paragraph)
    return [candidate for candidate in candidates if candidate]


def compress_query_contexts(
    query: str,
    paragraphs: Sequence[str],
    num_tokens: int,
    *,
    dedup_threshold: float = 0.9,
    min_similarity: float = 0.2,
    embedder: Embedder | None = None,
    token_counter: _TokenCounter | None = None,
) -> List[str]:
    """Extract query-relevant sentence contexts under a token budget.

    Paragraphs are deduplicated before their sentences are ranked by cosine
    similarity to the query. Selected sentences from the same paragraph are
    returned as one context in their original order.
    """

    query = query.strip()
    if not query or num_tokens <= 0:
        return []

    from .deduplication import deduplicate_texts
    from .embeddings import SentenceTransformerEmbedder, TokenCounter
    from .utils import cosine_similarity_to_vector, flatten_paragraphs, split_sentences

    cleaned_paragraphs = flatten_paragraphs(paragraphs)
    if not cleaned_paragraphs:
        return []

    token_counter = token_counter or TokenCounter()
    embedder = embedder or SentenceTransformerEmbedder(
        model_name="sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
    )
    deduped = deduplicate_texts(
        cleaned_paragraphs,
        threshold=dedup_threshold,
        embedder=embedder,
    )

    sentences: List[str] = []
    sentence_sources: List[tuple[int, int]] = []
    for paragraph_idx, paragraph in enumerate(deduped.unique_texts):
        for sentence_idx, sentence in enumerate(split_sentences(paragraph)):
            sentences.append(sentence)
            sentence_sources.append((paragraph_idx, sentence_idx))

    if not sentences:
        return []

    embeddings = embedder.encode([query, *sentences])
    similarities = cosine_similarity_to_vector(embeddings[1:], embeddings[0])
    ranked_indices = sorted(
        range(len(sentences)),
        key=lambda idx: (-float(similarities[idx]), idx),
    )

    selected_by_paragraph: dict[int, List[tuple[int, str]]] = {}
    paragraph_relevance: dict[int, float] = {}
    total_tokens = 0
    for idx in ranked_indices:
        similarity = float(similarities[idx])
        if similarity < min_similarity:
            break

        sentence = sentences[idx]
        sentence_tokens = token_counter.count_tokens(sentence)
        if sentence_tokens == 0 or total_tokens + sentence_tokens > num_tokens:
            continue

        paragraph_idx, sentence_idx = sentence_sources[idx]
        selected_by_paragraph.setdefault(paragraph_idx, []).append((sentence_idx, sentence))
        paragraph_relevance[paragraph_idx] = max(
            paragraph_relevance.get(paragraph_idx, similarity),
            similarity,
        )
        total_tokens += sentence_tokens

    ranked_paragraphs = sorted(
        selected_by_paragraph,
        key=lambda idx: (-paragraph_relevance[idx], idx),
    )
    return [
        " ".join(sentence for _, sentence in sorted(selected_by_paragraph[idx]))
        for idx in ranked_paragraphs
    ]



def semantic_compress_contexts(
    paragraphs: Sequence[str],
    num_tokens: int,
    *,
    dedup_threshold: float = 0.9,
    similarity_budget_threshold: float = 0.8,
    paragraph_summary_max_sentences: int = 2,
    long_paragraph_token_threshold: int = 120,
    embedder: Embedder | None = None,
    token_counter: _TokenCounter | None = None,
) -> List[str]:
    """Compress many paragraphs into a representative subset under a token budget.

    Strategy:
    1. Clean and optionally summarize very long paragraphs.
    2. Deduplicate semantically redundant candidates.
    3. Score by similarity to corpus centroid.
    4. Select with an MMR-like coverage/diversity tradeoff under the token budget.
    """

    if num_tokens <= 0:
        return []

    from .deduplication import deduplicate_texts
    from .embeddings import SentenceTransformerEmbedder, TokenCounter
    from .summarization import summarize_text
    from .utils import cosine_similarity_matrix, cosine_similarity_to_vector

    token_counter = token_counter or TokenCounter()
    embedder = embedder or SentenceTransformerEmbedder()

    candidates = _prepare_candidates(
        paragraphs,
        paragraph_summary_max_sentences=paragraph_summary_max_sentences,
        long_paragraph_token_threshold=long_paragraph_token_threshold,
        embedder=embedder,
        token_counter=token_counter,
    )
    if not candidates:
        return []

    deduped = deduplicate_texts(candidates, threshold=dedup_threshold, embedder=embedder)
    unique_candidates = deduped.unique_texts
    if not unique_candidates:
        return []

    embeddings = embedder.encode(unique_candidates)
    pairwise_similarity = cosine_similarity_matrix(embeddings)
    centroid = embeddings.mean(axis=0)
    importance = cosine_similarity_to_vector(embeddings, centroid)

    selected: List[int] = []
    remaining = set(range(len(unique_candidates)))
    token_total = 0

    while remaining:
        best_idx = None
        best_score = None
        for idx in remaining:
            candidate = unique_candidates[idx]
            candidate_tokens = token_counter.count_tokens(candidate)
            if selected and token_total + candidate_tokens > num_tokens:
                continue
            redundancy = max((pairwise_similarity[idx, chosen] for chosen in selected), default=0.0)
            score = 0.7 * importance[idx] - 0.3 * redundancy
            if redundancy >= similarity_budget_threshold:
                score -= 0.1
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break

        candidate = unique_candidates[best_idx]
        candidate_tokens = token_counter.count_tokens(candidate)
        if token_total + candidate_tokens > num_tokens and not selected:
            summary = summarize_text(
                candidate,
                max_sentences=1,
                max_tokens=num_tokens,
                embedder=embedder,
                token_counter=token_counter,
            )
            if summary and token_counter.count_tokens(summary) <= num_tokens:
                return [summary]
            break

        selected.append(best_idx)
        remaining.remove(best_idx)
        token_total += candidate_tokens

        if token_total >= num_tokens:
            break

    return [unique_candidates[idx] for idx in selected]



# A single compiled Unicode-aware regex. Counts words/numbers and individual
# punctuation/symbols, not model-specific subword tokens. No external tokenizer.
_LEX_TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
_LEX_SENTENCE = re.compile(r"(?<=[.!?。！？।])\s+|(?<=[。！？।])(?=\S)|\n+")
_LEX_STOP_WORDS = frozenset("""
    a an the and or but if of at by for with about as into through from to in
    on out over under up down is am are was were be been being it its this
    that these those they them their he she his her we our you your i me my
    do does did have has had can could would should will shall may might
    which who whom what when where how there here than then also very just
""".split())


@dataclass(slots=True)
class _LexCandidate:
    text: str
    paragraph: int
    position: int
    size: int
    terms: frozenset[str]
    shingles: frozenset[tuple[str, str]]
    score: float = 0.0


def lexical_tokenize(text: str) -> List[str]:
    """Return fast, case-preserving lexical tokens (words and punctuation)."""
    return _LEX_TOKEN.findall(text)


def _lexical_terms(tokens: Sequence[str]) -> frozenset[str]:
    words = frozenset(token.casefold() for token in tokens if token[0].isalnum() or token[0] == '_')
    return words - _LEX_STOP_WORDS or words or frozenset(tokens)


def lexical_compress_contexts(
    paragraphs: Sequence[str],
    num_tokens: int,
    *,
    query: str | None = None,
    dedup_threshold: float = 0.9,
    similarity_budget_threshold: float = 0.8,
    long_paragraph_token_threshold: int = 120,
    paragraph_summary_max_sentences: int = 2,
    token_counter: _TokenCounter | None = None,
) -> List[str]:
    """Extract representative or query-relevant text without vector embeddings.

    Uses Unicode regex tokenization, corpus document frequency (or query term
    overlap), exact token-sequence deduplication, and bigram coverage to avoid
    repeated content. Two ranked passes prioritize diversity, then fill the
    remaining budget. No model, network, or pairwise similarity matrix is used.

    The default budget counts lexical tokens (including punctuation). Supply a
    compatible ``count_tokens(text)`` counter for a model-specific budget.
    The budget is the sum of token counts of the returned contexts, excluding
    any separators or prompt wrappers added by the caller. Output is extractive
    and follows source order. Very long sentences are split at token boundaries.
    Query mode requires literal matching of at least one content term; it does
    not infer synonyms. Long paragraphs have a configurable sentence/chunk cap.
    """
    if num_tokens <= 0:
        return []
    if not 0.0 <= dedup_threshold <= 1.0 or not 0.0 <= similarity_budget_threshold <= 1.0:
        raise ValueError("similarity thresholds must be between 0 and 1")
    if long_paragraph_token_threshold <= 0 or paragraph_summary_max_sentences <= 0:
        raise ValueError("paragraph limits must be positive")

    query_terms = _lexical_terms(lexical_tokenize(query)) if query is not None else None
    if query is not None and not query_terms:
        return []

    # The regex count is reused; a custom budget counter is called only on
    # candidate selection. Avoid importing any of the semantic dependencies.
    chunk_size = min(num_tokens, long_paragraph_token_threshold)
    candidates: List[_LexCandidate] = []
    seen: set[tuple[str, ...]] = set()
    df: Counter[str] = Counter()
    long_paragraphs: set[int] = set()

    for paragraph_idx, raw in enumerate(paragraphs):
        paragraph = raw.strip()
        if not paragraph:
            continue
        paragraph_size = 0
        position = 0
        for sentence in _LEX_SENTENCE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            matches = list(_LEX_TOKEN.finditer(sentence))
            paragraph_size += len(matches)
            for start in range(0, len(matches), chunk_size):
                group = matches[start:start + chunk_size]
                # Keep original spelling, punctuation and intra-unit whitespace.
                text = sentence[group[0].start():group[-1].end()]
                tokens = tuple(match.group().casefold() for match in group)
                current_position = position
                position += 1
                if tokens in seen:
                    continue
                seen.add(tokens)
                terms = _lexical_terms(tokens)
                df.update(terms)
                words = [t for t in tokens if t[0].isalnum() or t[0] == '_']
                shingles = frozenset(zip(words, words[1:]))
                candidates.append(_LexCandidate(text, paragraph_idx, current_position,
                                                len(tokens), terms, shingles))
        if paragraph_size > long_paragraph_token_threshold:
            long_paragraphs.add(paragraph_idx)

    if not candidates:
        return []

    # Recurring terms represent the corpus, but logarithmic weighting stops
    # repeated vocabulary from dominating. Query mode favors rare query terms.
    if query_terms is None:
        weights = {term: math.log1p(freq) for term, freq in df.items()}
        for candidate in candidates:
            candidate.score = sum(weights[t] for t in sorted(candidate.terms)) / math.sqrt(max(candidate.size, 1))
    else:
        weights = {term: 1.0 + math.log((len(candidates) + 1) / (df[term] + 1)) for term in query_terms}
        for candidate in candidates:
            matched = candidate.terms & query_terms
            candidate.score = sum(weights[t] for t in sorted(matched)) / math.sqrt(max(candidate.size, 1))

    ranked = sorted(candidates, key=lambda c: (-c.score, c.paragraph, c.position))
    covered: set[tuple[str, str]] = set()
    selected: dict[int, List[_LexCandidate]] = {}
    # Cache actual per-context cost to enforce the budget after joining units.
    costs: dict[int, int] = {}
    total = 0
    deferred: List[_LexCandidate] = []

    def select(candidate: _LexCandidate) -> None:
        nonlocal total
        current = selected.get(candidate.paragraph, [])
        if candidate.paragraph in long_paragraphs and len(current) >= paragraph_summary_max_sentences:
            return
        old_cost = costs.get(candidate.paragraph, 0)
        if token_counter is None:
            new_cost = old_cost + candidate.size
        else:
            proposed = sorted([*current, candidate], key=lambda c: c.position)
            new_cost = token_counter.count_tokens(" ".join(c.text for c in proposed))
        if new_cost <= 0 or total - old_cost + new_cost > num_tokens:
            return
        selected.setdefault(candidate.paragraph, []).append(candidate)
        costs[candidate.paragraph] = new_cost
        total += new_cost - old_cost
        covered.update(candidate.shingles)

    def redundancy(candidate: _LexCandidate) -> float:
        # Short units use exact deduplication only to avoid accidentally
        # suppressing short but distinct facts. Ordered bigrams retain negation.
        if len(candidate.shingles) < 4:
            return 0.0
        return len(candidate.shingles & covered) / len(candidate.shingles)

    for candidate in ranked:
        if total >= num_tokens or candidate.score <= 0:
            break
        overlap = redundancy(candidate)
        if overlap > 0 and overlap >= dedup_threshold:
            continue
        if overlap > 0 and overlap >= similarity_budget_threshold:
            deferred.append(candidate)
        else:
            select(candidate)

    for candidate in deferred:
        if total >= num_tokens:
            break
        overlap = redundancy(candidate)
        if overlap == 0 or overlap < dedup_threshold:
            select(candidate)

    return [" ".join(c.text for c in sorted(selected[idx], key=lambda c: c.position))
            for idx in sorted(selected)]


compress_contexts = lexical_compress_contexts
