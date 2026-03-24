"""
Evaluation utilities using manual TF-IDF + PyTorch cosine similarity.

Important constraints:
- No scikit-learn usage.
- Tokenization + TF-IDF are implemented manually in pure Python.
- Vector math and similarity are computed with PyTorch tensors.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    """
    Tokenize text by lowercasing and extracting alphanumeric tokens.

    This approximates "split on whitespace and punctuation" while being robust
    to repeated punctuation and mixed casing.
    """
    text = (text or "").lower()
    return _TOKEN_RE.findall(text)


def _tf(tokens: List[str]) -> Dict[str, float]:
    """
    Compute term frequency for a single document as count / total_tokens.
    """
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = float(len(tokens))
    return {t: c / total for t, c in counts.items()}


def _idf(doc_tokens: List[List[str]]) -> Dict[str, float]:
    """
    Compute inverse document frequency across all documents.

    Uses a smoothed IDF:
      idf(t) = log((N + 1) / (df(t) + 1)) + 1
    """
    N = len(doc_tokens)
    df = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    return {t: math.log((N + 1.0) / (df_t + 1.0)) + 1.0 for t, df_t in df.items()}


def _tfidf_vector(tokens: List[str], idf: Dict[str, float], vocab: List[str]) -> torch.Tensor:
    """
    Build a TF-IDF vector as a PyTorch float tensor in a fixed vocab order.
    """
    tf = _tf(tokens)
    vec = [float(tf.get(term, 0.0) * idf.get(term, 0.0)) for term in vocab]
    return torch.tensor(vec, dtype=torch.float32)


def keyword_match_score(text_a: str, text_b: str) -> float:
    """
    Compute cosine similarity between two texts using manual TF-IDF + PyTorch.
    """
    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)

    # Build IDF over both documents only (as requested).
    idf = _idf([toks_a, toks_b])
    vocab = sorted(idf.keys())

    if not vocab:
        return 0.0

    vec_a = _tfidf_vector(toks_a, idf, vocab)
    vec_b = _tfidf_vector(toks_b, idf, vocab)

    # Avoid NaNs when one vector is all zeros (can happen with empty inputs).
    if torch.all(vec_a == 0) or torch.all(vec_b == 0):
        return 0.0

    sim = F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item()
    # Numerical safety: clamp into [0, 1] range for interpretability.
    return float(max(0.0, min(1.0, sim)))


def evaluate_improvement(original_resume: str, job_description: str, generated_output: str) -> Dict[str, float]:
    """
    Evaluate keyword alignment improvement using cosine similarity lift.

    - before_score: similarity(original_resume, job_description)
    - after_score: similarity(generated_output, job_description)
    - keyword_lift: after - before
    """
    before = keyword_match_score(original_resume, job_description)
    after = keyword_match_score(generated_output, job_description)
    return {
        "before_score": float(before),
        "after_score": float(after),
        "keyword_lift": float(after - before),
    }

