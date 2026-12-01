"""
BM25 hard negatives (as in the DPR paper): passages that BM25 ranks high for a training query but that
are not relevant to it. They share words with the question without answering it, so they are much
harder to tell apart from the positives than random in-batch negatives.
"""
import json
import os

import numpy as np

from src.retrievers.bm25 import BM25


def mine_bm25_negatives(train_ds, documents, rank_from=10, rank_to=30, batch_size=256):
    """
    For each training query, the non-relevant passages at BM25 ranks [rank_from, rank_to).
    Skipping the very top ranks lowers the risk of picking relevant passages that were never labelled.
    Returns: {query_id: [document_id, ...]}
    """
    bm25 = BM25(documents=documents)
    doc_ids = [d.GetId() for d in bm25.index.GetDocuments()]
    negatives = {}
    for s in range(0, len(train_ds), batch_size):
        rows = train_ds[s:s + batch_size]
        scores = bm25.CalculateScores(rows['question']) # (n_queries, N_docs)
        top = np.argsort(-scores, axis=1)[:, :5 * rank_to + 10] # spare room: positives and duplicates get dropped
        for qid, positives, ranked in zip(rows['query_id'], rows['document_id'], top):
            ranked = list(dict.fromkeys(doc_ids[j] for j in ranked if doc_ids[j] not in positives)) # dedupe
            negatives[qid] = ranked[rank_from:rank_to]
        print(f'mined BM25 negatives for {min(s + batch_size, len(train_ds))}/{len(train_ds)} queries')
    return negatives


def load_or_mine(path, train_ds, documents, rank_from, rank_to):
    """Mining only needs to run once per dataset: the result is cached as JSON at `path`."""
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved['rank_from'] == rank_from and saved['rank_to'] == rank_to:
            return saved['negatives']
    negatives = mine_bm25_negatives(train_ds, documents, rank_from, rank_to)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'rank_from': rank_from, 'rank_to': rank_to, 'negatives': negatives}, f)
    return negatives
