import random
import torch

def build_batch(rows, max_pos=None, negatives=None, doc_texts=None, n_neg=1):
    """
    @param rows: a slice of corpus.train (dict of lists)
    @param max_pos: if set, use at most this many randomly chosen positives per query (caps memory)
    @param negatives: optional {query_id: [document_id, ...]} BM25 hard-negative candidates
    @param doc_texts: {document_id: text}, needed with negatives
    @param n_neg: hard negatives sampled per query from its candidates
    Returns: query texts, unique document texts, (B_q, B_d) bool positive mask
    """
    queries_text = rows['question']
    unique_documents, unique_documents_text = [], []

    def add(doc_id, text):
        if doc_id not in unique_documents:
            unique_documents.append(doc_id)
            unique_documents_text.append(text)

    for i, doc_list in enumerate(rows['document_id']):
        idx = list(range(len(doc_list)))
        if max_pos is not None and len(idx) > max_pos:
            idx = random.sample(idx, max_pos)
        for j in idx:
            add(doc_list[j], rows['text'][i][j])

    # hard negatives are extra documents with no positive in the mask: every query in the batch sees them
    if negatives is not None:
        for qid in rows['query_id']:
            candidates = negatives.get(qid, [])
            for doc_id in random.sample(candidates, min(n_neg, len(candidates))):
                add(doc_id, doc_texts[doc_id])

    document_to_idx = {doc_id: k for k, doc_id in enumerate(unique_documents)}
    mask = torch.zeros((len(queries_text), len(unique_documents)), dtype=torch.bool)

    # mark every positive of query i that is present in the batch (sampled or not, or drawn as
    # another query's hard negative)
    for i, doc_list in enumerate(rows['document_id']):
        for doc_id in doc_list:
            if doc_id in document_to_idx:
                mask[i, document_to_idx[doc_id]] = True

    return queries_text, unique_documents_text, mask
