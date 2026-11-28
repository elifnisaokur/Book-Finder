"""Stage 6 - matching OCR text with the user's query.

OCR output is noisy (substituted / dropped characters, extra author or
publisher words), so exact string comparison is useless. We use the
Levenshtein edit distance d(a, b) = minimum number of single-character
insertions, deletions and substitutions turning a into b (dynamic programming,
O(|a| |b|)), turned into a similarity  sim = 1 - d / max(|a|, |b|).

Three complementary scores, the final score is their maximum:
  full     sim(query, text)                    good when the spine shows only the title
  partial  best sim(query, window of text)     title embedded in longer text
  token    mean over query words of the best    robust to word order and to OCR
           matching OCR word (length-weighted)   splitting/merging words
"""

from __future__ import annotations

import re
import unicodedata

_TR_FOLD = str.maketrans({"ı": "i", "İ": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
                          "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"})


def normalize(text: str) -> str:
    """Lower-case, fold Turkish/accented letters to ASCII, keep only [a-z0-9 ]."""
    text = text.translate(_TR_FOLD)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def levenshtein(a: str, b: str) -> int:
    """Edit distance with two DP rows: D[i][j] = min(D[i-1][j] + 1,      deletion
                                                     D[i][j-1] + 1,      insertion
                                                     D[i-1][j-1] + [a_i != b_j])"""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def partial_similarity(query: str, text: str) -> float:
    """Best similarity between the query and any equally long window of text."""
    if len(text) <= len(query):
        return similarity(query, text)
    n = len(query)
    return max(similarity(query, text[i:i + n]) for i in range(len(text) - n + 1))


def token_similarity(query: str, text: str) -> float:
    q_tokens = [t for t in query.split() if len(t) >= 2] or query.split()
    t_tokens = text.split()
    if not q_tokens or not t_tokens:
        return 0.0
    num = sum(len(q) * max(similarity(q, t) for t in t_tokens) for q in q_tokens)
    return num / sum(len(q) for q in q_tokens)


def match_score(query: str, ocr_text: str) -> dict:
    q, t = normalize(query), normalize(ocr_text)
    if not q or not t:
        return {"score": 0.0, "full": 0.0, "partial": 0.0, "token": 0.0}
    s = {"full": similarity(q, t),
         "partial": partial_similarity(q.replace(" ", ""), t.replace(" ", "")),
         "token": token_similarity(q, t)}
    s["score"] = max(s.values())
    return s
