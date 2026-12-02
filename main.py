import hydra
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR

from src.training.trainer import Trainer
from src.training.hard_negatives import load_or_mine
import torch
import os

@hydra.main(config_path='config', config_name='config', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    test_queries =  [Query(corpus.test['question'][idx], 
                           id=corpus.test['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           ) 
                        for idx in range(corpus.test.num_rows)
                    ]
    
    ### Initialize Retriever class
    retrievers = {'tf-idf': TFIDF, 'bm25': BM25, 'dpr': DPR}

    if cfg.retriever.method == 'dpr':
        impl = cfg.model.doc_encoder.get('implementation', 'hf')
        run = (f"{cfg.dataset.name}_{'own_' if impl == 'own' else ''}ep{cfg.train.epochs}_bs{cfg.train.batch_size}"
               f"_len{cfg.train.max_length}_{cfg.retriever.similarity}")
        retriever = DPR(cfg, documents=corpus.all_documents)
        L = cfg.retriever.index_max_length
        if cfg.get('checkpoint'):
            # evaluate a trained model without retraining: load its weights, reuse its saved corpus embeddings
            run = os.path.basename(os.path.dirname(os.path.abspath(cfg.checkpoint)))
            retriever.load_state_dict(torch.load(cfg.checkpoint, map_location=retriever.device))
            retriever.encode_corpus(max_length=L, cache_path=f'outputs/embeddings/{run}_{L}.pt')
            evaluate(cfg, retriever, train_queries, val_queries, test_queries)
            return
        negatives, doc_texts = None, None
        if cfg.train.hard_negatives > 0:
            run += f'_hn{cfg.train.hard_negatives}'
            negatives = load_or_mine(f'{cfg.base_path}/retrieval_data/{cfg.dataset.name}_bm25_negatives.json',
                                     corpus.train, corpus.all_documents,
                                     cfg.train.hn_rank_from, cfg.train.hn_rank_to)
            doc_texts = {d.GetId(): d.GetText() for d in retriever.index.GetDocuments()}
        Trainer(cfg, negatives, doc_texts).train(retriever, corpus.train, corpus.val, save_dir=f'outputs/models/{run}', val_queries=val_queries)
        retriever.encode_corpus(max_length=L)                              # no cache: always fresh weights
        retriever.save_embeddings(f'outputs/embeddings/{run}_{L}.pt', L)
    else:
        retriever = retrievers[cfg.retriever.method](documents=corpus.all_documents)
    
    evaluate(cfg, retriever, train_queries, val_queries, test_queries)


def evaluate(cfg, retriever, train_queries, val_queries, test_queries):
    """Retrieve the top-k documents for each query and print recall / precision / MRR @ top_k per split."""
    splits = {'train': train_queries, 'val': val_queries, 'test': test_queries}
    for name in cfg.get('eval_splits', ['train', 'val', 'test']):
        relevancies = retrieveQueryAndGetRelevancies(retriever, splits[name], k=cfg.top_k)
        print(f'{name.capitalize()} results @{cfg.top_k}: {Evaluate(relevancies, splits[name])}')

if __name__ == '__main__':
    main()

# We can run the experiments with Hydra 
# .venv/bin/python main.py retriever=bm25
# .venv/bin/python main.py retriever=tf_idf
# .venv/bin/python main.py retriever=dpr