"""Small in-memory BM25 index for revision retrieval inside the Builder boundary."""

from collections import Counter
import math
import re


def search(propositions, query, limit=8):
    docs = list(propositions)
    if not docs:
        return []
    words = lambda text: re.findall(r"\w+", text.casefold())
    counts = [Counter(words(p.text)) for p in docs]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / len(lengths) or 1
    scored = []
    for index, (prop, count, length) in enumerate(zip(docs, counts, lengths)):
        score = 0.0
        for term in set(words(query)):
            frequency = count[term]
            df = sum(term in other for other in counts)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            score += (
                idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / avg))
            )
        scored.append((score, index, prop))
    return [
        p
        for score, _, p in sorted(scored, key=lambda row: (-row[0], row[1]))[:limit]
        if score > 0
    ]
