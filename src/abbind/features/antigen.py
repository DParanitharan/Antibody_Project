"""Blocks for the antigen-side arm: one chain, ESM-C instead of AbLang2.

The shared embedding path assumes a heavy/light pair, so the three reductions are
written out again here for a single sequence rather than padded with a dummy
second chain, which would put a block of zeros in every feature vector.

The amino-acid column order is read from ESM-C's tokenizer, never assumed: its
20 residues sit at ids 4-23, not 0-19.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

from abbind.features.embeddings import _window
from abbind.mutations import AMINO_ACIDS, aggregate_llr, parse_tokens

log = logging.getLogger(__name__)
REDUCTIONS = ("whole_absolute", "whole_delta", "local_delta")
_AA_POSITION = {letter: index for index, letter in enumerate(AMINO_ACIDS)}


@lru_cache(maxsize=1)
def _aa_columns() -> tuple[int, ...]:
    """ESM-C vocabulary ids for the 20 residues, in `AMINO_ACIDS` order."""
    from esm.tokenization import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    return tuple(tokenizer.convert_tokens_to_ids(letter) for letter in AMINO_ACIDS)


def encode_all(sequences, runner, want_logits: bool = False,
               progress_every: int = 25) -> dict:
    """sequence -> (embeddings, logits). One forward pass per distinct sequence."""
    distinct = sorted(set(sequences))
    out = {}
    for index, sequence in enumerate(distinct, start=1):
        out[sequence] = runner.encode(sequence, want_logits=want_logits)
        if progress_every and index % progress_every == 0:
            log.info("esm-c %d/%d sequences", index, len(distinct))
    return out


def build_embeddings(frame: pd.DataFrame, runner, reduction: str,
                     neighbourhood: int = 2, cache: dict | None = None) -> pd.DataFrame:
    """One reduction of the antigen embedding, one row per row of ``frame``."""
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    if cache is None:
        cache = encode_all(
            list(frame["antigen_mut"]) + list(frame["antigen_wt"]), runner
        )
    dim = next(iter(cache.values()))[0].shape[1]

    vectors = []
    for row in frame.itertuples():
        mutant = cache[row.antigen_mut][0]
        wild = cache[row.antigen_wt][0]
        if reduction == "whole_absolute":
            vector = mutant.mean(axis=0)
        elif reduction == "whole_delta":
            vector = mutant.mean(axis=0) - wild.mean(axis=0)
        else:
            vector = _local(mutant, wild, row.muts, neighbourhood, dim)
        vectors.append(np.asarray(vector, dtype=np.float32))

    columns = [f"ag_{reduction}_{i}" for i in range(dim)]
    return pd.DataFrame(np.vstack(vectors), columns=columns, index=frame.index)


def _local(mutant, wild, muts: str, neighbourhood: int, dim: int) -> np.ndarray:
    pieces = []
    for _, position, _, _ in parse_tokens(muts):
        if position >= len(mutant) or position >= len(wild):
            continue
        index = _window(position, min(len(mutant), len(wild)), neighbourhood)
        pieces.append((mutant[index] - wild[index]).mean(axis=0))
    if not pieces:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(pieces, axis=0)


def log_prob_table(logits: np.ndarray) -> np.ndarray:
    """ESM-C logits -> per-position log P(residue), shape ``(len, 20)``."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    normalised = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return normalised[:, list(_aa_columns())]


def build_likelihood(frame: pd.DataFrame, runner) -> pd.DataFrame:
    """Antigen-side LLR block, via the wild-type marginal.

    One pass per distinct wild-type antigen serves all its variants.
    """
    tables = {
        sequence: log_prob_table(runner.encode(sequence, want_logits=True)[1])
        for sequence in sorted(set(frame["antigen_wt"]))
    }
    records = []
    for row in frame.itertuples():
        table = tables[row.antigen_wt]
        values = [
            table[position, _AA_POSITION[to]] - table[position, _AA_POSITION[frm]]
            for _, position, frm, to in parse_tokens(row.muts)
            if position < len(table)
        ]
        records.append(aggregate_llr(np.asarray(values, dtype=float)))
    return pd.DataFrame(records, index=frame.index)
