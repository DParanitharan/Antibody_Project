"""Block 3: the embedding method, three nested reductions.

``whole_absolute`` is the project proposal's method, ``whole_delta`` removes the
complex-level constant, and ``local_delta`` describes only the mutated positions
and their neighbourhood. There is no antigen reduction: for an antibody-side
mutation the antigen is identical in both variants, so its delta is exactly zero.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from abbind.mutations import parse_tokens

log = logging.getLogger(__name__)

REDUCTIONS = ("whole_absolute", "whole_delta", "local_delta", "cdr_absolute")


def _window(position: int, length: int, neighbourhood: int) -> list[int]:
    low = max(0, position - neighbourhood)
    high = min(length, position + neighbourhood + 1)
    return list(range(low, high))


def _local_delta(mutant, wild, tokens, neighbourhood: int, dim: int) -> np.ndarray:
    """Mean embedding shift over mutated positions and their neighbours."""
    pieces = []
    for chain, position, _, _ in tokens:
        mut_chain = mutant[0] if chain == "H" else mutant[1]
        wt_chain = wild[0] if chain == "H" else wild[1]
        if position >= len(mut_chain) or position >= len(wt_chain):
            continue
        index = _window(position, min(len(mut_chain), len(wt_chain)), neighbourhood)
        pieces.append((mut_chain[index] - wt_chain[index]).mean(axis=0))
    if not pieces:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(pieces, axis=0).astype(np.float32)


def _cdr_absolute(mutant, heavy_cdr, light_cdr, dim: int) -> np.ndarray:
    """Mean-pool each of the six CDR loops. A*STAR only --- needs CDR spans."""
    pieces = []
    for chain_embedding, ranges in ((mutant[0], heavy_cdr), (mutant[1], light_cdr)):
        for start, end in ranges:
            segment = chain_embedding[start : end + 1]
            pieces.append(
                segment.mean(axis=0) if len(segment) else np.zeros(dim, dtype=np.float32)
            )
    return np.concatenate(pieces).astype(np.float32)


def build(frame: pd.DataFrame, runner, reduction: str, neighbourhood: int = 2,
          batch_size: int = 16, progress_every: int = 0) -> pd.DataFrame:
    """Reduced embedding features, one row per row of ``frame``.

    Per-residue matrices are reduced per batch then discarded: keeping them
    would be ~8 GB for AbBiBench's 67,453 sequences. Wild-type matrices are held
    in full, as there are only a handful and every delta needs one.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    dim = runner.embed_dim

    wild_pairs = sorted({(r.vh_wt, r.vl_wt) for r in frame.itertuples()})
    wild_cache = dict(zip(wild_pairs, runner.embeddings(list(wild_pairs)), strict=True))

    mutant_pairs = sorted({(r.vh_mut, r.vl_mut) for r in frame.itertuples()})
    reduced: dict[tuple[str, str], np.ndarray] = {}
    needs_wild = reduction in {"whole_delta", "local_delta"}

    # Rows are keyed by mutant sequence, but local_delta also needs that row's
    # own token list, so collect one representative row per unique sequence.
    representative = {}
    for row in frame.itertuples():
        representative.setdefault((row.vh_mut, row.vl_mut), row)

    for start in range(0, len(mutant_pairs), batch_size):
        chunk = mutant_pairs[start : start + batch_size]
        for pair, mutant in zip(chunk, runner.embeddings(list(chunk)), strict=True):
            row = representative[pair]
            wild = wild_cache[(row.vh_wt, row.vl_wt)] if needs_wild else None
            if reduction == "whole_absolute":
                vector = np.concatenate([mutant[0].mean(0), mutant[1].mean(0)])
            elif reduction == "whole_delta":
                vector = np.concatenate([
                    mutant[0].mean(0) - wild[0].mean(0),
                    mutant[1].mean(0) - wild[1].mean(0),
                ])
            elif reduction == "local_delta":
                vector = _local_delta(mutant, wild, parse_tokens(row.muts), neighbourhood, dim)
            else:
                vector = _cdr_absolute(mutant, row.vh_cdr, row.vl_cdr, dim)
            reduced[pair] = vector.astype(np.float32)
        if progress_every and (start // batch_size) % progress_every == 0:
            log.info("embeddings %d/%d", min(start + batch_size, len(mutant_pairs)),
                     len(mutant_pairs))

    matrix = np.vstack([reduced[(r.vh_mut, r.vl_mut)] for r in frame.itertuples()])
    columns = [f"{reduction}_{i}" for i in range(matrix.shape[1])]
    return pd.DataFrame(matrix, columns=columns, index=frame.index)


def antigen_delta_is_zero(runner, epitope_sequences) -> dict:
    """Confirm the antigen embedding cannot contribute to an antibody-side delta.

    Measured rather than argued, because the project proposal specifies
    concatenating an antigen embedding.
    """
    norms = []
    for sequence in sorted(set(epitope_sequences)):
        first, _ = runner.encode(sequence)
        second, _ = runner.encode(sequence)
        norms.append(float(np.linalg.norm(first.mean(0) - second.mean(0))))
    return {
        "n_antigens": len(norms),
        "median_delta_norm": float(np.median(norms)) if norms else float("nan"),
        "max_delta_norm": float(np.max(norms)) if norms else float("nan"),
    }
