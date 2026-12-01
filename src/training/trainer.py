import json
import os
import time

import torch
from src.training.loss import DPRLoss
from src.training.batching import build_batch
from src.training.grad_cache import grad_cache_step, encode_in_chunks
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate


class Trainer:
    def __init__(self, cfg, hard_negatives=None, doc_texts=None):
        """
        @param hard_negatives: optional {query_id: [document_id, ...]} BM25 negatives for the training queries
        @param doc_texts: {document_id: text}, needed with hard_negatives
        """
        self.cfg = cfg
        self.hard_negatives = hard_negatives
        self.doc_texts = doc_texts
        t = self.cfg.retriever.temperature if self.cfg.retriever.similarity == 'cosine' else 1.0
        self.criterion = DPRLoss(temperature=t)
        self.history = {'step': [], 'epoch': []}

    def _encoders(self, dpr):
        encode_q = dpr.encode_queries
        encode_d = lambda texts: dpr.encode_documents(texts, max_length=self.cfg.train.max_length)
        return encode_q, encode_d

    def _chunk_size(self):
        """Encoder chunk size for gradient caching; None = encode the whole batch at once (no caching)."""
        c = self.cfg.train.get('chunk_size', None)
        return None if c is None or c >= self.cfg.train.batch_size else c

    def _train_step(self, dpr, rows):
        """Forward + backward on one contrastive batch. Returns the loss (detached)."""
        q_texts, d_texts, pos_mask = build_batch(rows, max_pos=self.cfg.train.max_positives,
                                                 negatives=self.hard_negatives, doc_texts=self.doc_texts,
                                                 n_neg=self.cfg.train.get('hard_negatives', 0))
        encode_q, encode_d = self._encoders(dpr)
        loss_fn = lambda q, d: self.criterion(q, d, pos_mask)
        chunk = self._chunk_size()

        if chunk is None:                       # plain full-batch step
            loss = loss_fn(encode_q(q_texts), encode_d(d_texts))
            loss.backward()
            return loss.detach()
        # same gradient as the full batch, but only `chunk` texts are in the encoder graph at a time
        return grad_cache_step(encode_q, encode_d, q_texts, d_texts, loss_fn, chunk, dpr.device)

    @torch.no_grad()
    def evaluate_loss(self, dpr, ds):
        """Average in-batch loss on a split (e.g. corpus.val), cheap way to monitor overfitting.
        Uses the same batch size as training, so it is only comparable between runs with equal batch size
        (more in-batch negatives make the loss larger). No hard negatives here, only in-batch ones."""
        dpr.eval()
        B = self.cfg.train.batch_size
        encode_q, encode_d = self._encoders(dpr)
        chunk = self._chunk_size()
        losses = []
        for s in range(0, len(ds), B):
            q_texts, d_texts, pos_mask = build_batch(ds[s:s + B], max_pos=self.cfg.train.max_positives)
            q, _ = encode_in_chunks(encode_q, q_texts, chunk, dpr.device)
            d, _ = encode_in_chunks(encode_d, d_texts, chunk, dpr.device)
            losses.append(self.criterion(q, d, pos_mask).item())
        return sum(losses) / len(losses)

    @torch.no_grad()
    def evaluate_retrieval(self, dpr, queries):
        """Encode the corpus with the current weights and compute MRR / recall / precision @ top_k."""
        dpr.encode_corpus(max_length=self.cfg.train.get('val_index_max_length', 256))
        relevancies = retrieveQueryAndGetRelevancies(dpr, queries, k=self.cfg.top_k)
        return Evaluate(relevancies, queries)

    def _log_epoch(self, dpr, epoch, train_loss, val_ds, val_queries, save_dir):
        """Validation metrics after `epoch` completed epochs (epoch 0 = before training), saved to history.json."""
        row = {'epoch': epoch, 'train_loss': train_loss}
        if val_ds is not None:
            row['val_loss'] = self.evaluate_loss(dpr, val_ds)
        if val_queries is not None and self.cfg.train.get('val_retrieval', True):
            t0 = time.time()
            for name, value in self.evaluate_retrieval(dpr, val_queries).items():
                row[f'val_{name}@{self.cfg.top_k}'] = value
            row['val_retrieval_seconds'] = round(time.time() - t0, 1)
        self.history['epoch'].append(row)
        print('epoch ' + ' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()))
        self._save_history(save_dir)

    def _save_history(self, save_dir):
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            with open(f'{save_dir}/history.json', 'w') as f:
                json.dump(self.history, f, indent=1)

    def train(self, dpr, train_ds, val_ds=None, save_dir=None, val_queries=None):
        """
        @param dpr: DPR model (nn.Module containing both encoders)
        @param train_ds: corpus.train
        @param val_ds: corpus.val, optional, for validation loss after each epoch
        @param val_queries: list[Query] for the validation split, optional, for validation MRR / recall
                            after each epoch (re-encodes the whole corpus each time)
        Per-step train loss and per-epoch validation metrics are written to save_dir/history.json.
        """
        if self.cfg.train.gradient_checkpointing:
            dpr.query_encoder.model.gradient_checkpointing_enable()
            dpr.doc_encoder.model.gradient_checkpointing_enable()

        torch.manual_seed(self.cfg.train.get('seed', 0))       # reproducible shuffling / dropout
        opt = torch.optim.AdamW(dpr.parameters(), lr=self.cfg.train.lr)
        B = self.cfg.train.batch_size
        print(f'batch size {B} (in-batch negatives), encoder chunk size {self._chunk_size() or B}'
              f'{" with gradient caching" if self._chunk_size() else ""}, '
              f'{(len(train_ds) + B - 1) // B} steps per epoch')

        if self.cfg.train.get('eval_before_training', True):    # epoch 0 point for the training curve
            self._log_epoch(dpr, 0, None, val_ds, val_queries, save_dir)

        global_step = 0
        for epoch in range(self.cfg.train.epochs):
            dpr.train()                                         # dropout on
            order = torch.randperm(len(train_ds)).tolist()      # new shuffle each epoch
            running, epoch_total, t0 = 0.0, 0.0, time.time()
            for step, s in enumerate(range(0, len(order), B)):
                opt.zero_grad()
                loss = self._train_step(dpr, train_ds[order[s:s + B]]).item()
                opt.step()
                if dpr.device.type == 'mps':
                    torch.mps.empty_cache()     # release cached blocks so memory doesn't creep up

                global_step += 1
                running += loss
                epoch_total += loss
                self.history['step'].append({'step': global_step, 'epoch': epoch + min(1.0, (step + 1) * B / len(order)),
                                             'train_loss': loss})
                if (step + 1) % self.cfg.train.log_every == 0:
                    print(f'epoch {epoch} step {step + 1} train loss {running / self.cfg.train.log_every:.4f} '
                          f'({(time.time() - t0) / (step + 1):.1f} s/step)')
                    running = 0.0

            print(f'epoch {epoch} took {(time.time() - t0) / 60:.1f} min')
            self._log_epoch(dpr, epoch + 1, epoch_total / (step + 1), val_ds, val_queries, save_dir)

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(dpr.state_dict(), f'{save_dir}/epoch{epoch + 1}.pt')
        dpr.eval()
        return self.history
