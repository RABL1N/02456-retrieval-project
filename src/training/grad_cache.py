"""
Gradient caching (GradCache, Gao et al. 2021, "Scaling Deep Contrastive Learning Batch Size
under Memory Limited Setup") for the DPR contrastive loss.

The in-batch contrastive loss couples every query with every document in the batch, so the batch
cannot simply be split into gradient-accumulation steps. But the loss only depends on the encoders
through the final embeddings. GradCache uses that to split the computation in three:

  1. Embed the whole batch in small chunks WITHOUT building a graph (no activations are kept).
  2. Compute the full-batch loss on those embeddings and backpropagate it only to the embeddings.
     This gives d loss / d embedding for every query and document (the "gradient cache").
  3. Re-embed each chunk WITH a graph and backpropagate its cached embedding gradient through the
     encoder (chain rule: d loss / d theta = sum_i (d loss / d e_i) (d e_i / d theta)).
     Parameter gradients accumulate over the chunks.

The result is the gradient of the full-batch loss, but peak activation memory is that of one chunk.
The cost is one extra forward pass per example (roughly +30-50% time per epoch).

Dropout: step 3 must reproduce exactly the dropout masks of step 1, otherwise the cached gradients
belong to different embeddings. We record the RNG state before each chunk in step 1 and restore it
in step 3. Gradient checkpointing inside the encoder stays correct: torch.utils.checkpoint saves and
restores the RNG state itself for its own recomputation during step 3's backward.
"""
from contextlib import contextmanager

import torch


class RngState:
    """Snapshot of the CPU RNG and the accelerator RNG (CUDA or MPS) at the moment of creation."""

    def __init__(self, device: torch.device):
        self.device = device
        self.cpu = torch.get_rng_state()
        self.dev = None
        if device.type == 'cuda':
            self.dev = torch.cuda.get_rng_state(device)
        elif device.type == 'mps':
            self.dev = torch.mps.get_rng_state()

    def restore(self):
        torch.set_rng_state(self.cpu)
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(self.dev, self.device)
        elif self.device.type == 'mps':
            torch.mps.set_rng_state(self.dev)


@contextmanager
def replay_rng(state: RngState):
    """Run a block with the RNG reset to `state`, then put the RNG back to where it was."""
    after = RngState(state.device)
    state.restore()
    try:
        yield
    finally:
        after.restore()


def chunks(items, size):
    """Consecutive slices of `items` with at most `size` elements (all of `items` if size is None)."""
    size = size or len(items)
    return [items[s:s + size] for s in range(0, len(items), size)]


@torch.no_grad()
def encode_in_chunks(encode, items, chunk_size, device):
    """
    Step 1: embed `items` chunk by chunk without a graph.
    Returns: (N, D) embeddings, and the RNG state each chunk started from (for replay in step 3).
    """
    reps, states = [], []
    for part in chunks(items, chunk_size):
        states.append(RngState(device))
        reps.append(encode(part))
    return torch.cat(reps), states


def grad_cache_step(encode_q, encode_d, q_items, d_items, loss_fn, chunk_size, device):
    """
    Full-batch contrastive loss with gradient caching. Calls .backward() itself: after it returns,
    every encoder parameter holds the gradient of loss_fn(all queries, all documents)
    (added to whatever .grad held before, as with a normal .backward()).

    @param encode_q / encode_d: callables mapping a slice of q_items / d_items to (n, D) embeddings
    @param q_items / d_items:   anything sliceable, e.g. lists of strings
    @param loss_fn:             callable (q_emb (B_q, D), d_emb (B_d, D)) -> scalar loss
    @param chunk_size:          max number of queries or documents per encoder pass
    @param device:              device whose RNG the encoders use (for dropout replay)
    Returns: the loss value (detached scalar tensor)
    """
    # 1. graph-free forward of the whole batch
    q_reps, q_states = encode_in_chunks(encode_q, q_items, chunk_size, device)
    d_reps, d_states = encode_in_chunks(encode_d, d_items, chunk_size, device)

    # 2. full-batch loss, backpropagated only as far as the embeddings
    q_reps.requires_grad_(True)
    d_reps.requires_grad_(True)
    loss = loss_fn(q_reps, d_reps)
    loss.backward()
    q_grads = chunks(q_reps.grad, chunk_size)
    d_grads = chunks(d_reps.grad, chunk_size)

    # 3. re-embed each chunk with a graph (same dropout masks) and push its cached gradient through
    for encode, items, states, grads in ((encode_q, q_items, q_states, q_grads),
                                         (encode_d, d_items, d_states, d_grads)):
        for part, state, grad in zip(chunks(items, chunk_size), states, grads):
            with replay_rng(state):
                reps = encode(part)
            reps.backward(gradient=grad)    # surrogate for sum(grad * reps); frees this chunk's graph

    return loss.detach()
