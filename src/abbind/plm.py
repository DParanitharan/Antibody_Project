"""Language model runners: AbLang2 for antibodies, ESM-C for antigens.

Two products from one model: log-probabilities give the mutation LLR
``log P(to) - log P(from)``, per-residue embeddings give the embedding signal.

The wild-type marginal: every variant is a point mutant of one parent, so one
pass over the parent serves all its variants for the LLR. Embeddings get no such
saving, as the whole context changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}


@dataclass
class AbLang2:
    """AbLang2 paired heavy/light antibody language model.

    Loads the module and tokenizer directly instead of via
    ``ablang2.pretrained``, whose numbering mixin pulls in ANARCI and so a HMMER
    binary unavailable from PyPI. Nothing here needs numbering. Same weights.
    """

    device: str = "cpu"
    batch_size: int = 16
    _model: object = None
    _tokenizer: object = None
    _hparams: dict = None

    def __post_init__(self) -> None:
        import ablang2
        from ablang2.models.ablang2 import ablang as module
        from ablang2.models.ablang2 import tokenizers

        weights = Path(ablang2.__file__).parent / "model-weights-ablang2-paired"
        if not (weights / "model.pt").is_file():
            raise FileNotFoundError(
                f"AbLang2 weights not found at {weights}. They download on first use of "
                "ablang2.pretrained(), or can be extracted there from the project's "
                "Zenodo archive."
            )
        self._hparams = json.loads((weights / "hparams.json").read_text())
        h = self._hparams
        self._model = module.AbLang(
            vocab_size=h["vocab_size"], hidden_embed_size=h["hidden_embed_size"],
            n_attn_heads=h["n_attn_heads"], n_encoder_blocks=h["n_encoder_blocks"],
            padding_tkn=h["pad_tkn"], mask_tkn=h["mask_tkn"],
            layer_norm_eps=h["layer_norm_eps"], a_fn=h["a_fn"],
        )
        self._model.load_state_dict(
            torch.load(weights / "model.pt", map_location=self.device, weights_only=True)
        )
        self._model.to(self.device).eval()
        self._tokenizer = tokenizers.ABtokenizer()

    @property
    def embed_dim(self) -> int:
        return int(self._hparams["hidden_embed_size"])

    def _tokenize(self, pairs: list[tuple[str, str]]):
        """Tokenise ``heavy|light``; the separator lands at index ``len(heavy)``."""
        text = [f"{h}|{light}" for h, light in pairs]
        ids = self._tokenizer(text, pad=True, w_extra_tkns=False, device=self.device)
        if len(pairs) == 1:
            heavy, light = pairs[0]
            expected = len(heavy) + 1 + len(light)
            if ids.shape[1] != expected:
                raise ValueError(f"token length {ids.shape[1]} != expected {expected}")
            if int(ids[0, len(heavy)]) != self._tokenizer.aa_to_token["|"]:
                raise ValueError("chain separator is not at index len(heavy)")
        return ids

    @torch.no_grad()
    def log_probs(self, heavy: str, light: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-position log P(amino acid) for each chain, shape ``(len, 20)``."""
        ids = self._tokenize([(heavy, light)])
        logits = self._model(ids)[0]
        columns = [self._tokenizer.aa_to_token[a] for a in AMINO_ACIDS]
        table = torch.log_softmax(logits, -1)[:, columns].cpu().numpy()
        return table[: len(heavy)], table[len(heavy) + 1 : len(heavy) + 1 + len(light)]

    @torch.no_grad()
    def embeddings(self, pairs: list[tuple[str, str]]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per-residue embeddings per chain. Batched, since this is the slow path."""
        out = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start : start + self.batch_size]
            ids = self._tokenizer(
                [f"{h}|{light}" for h, light in chunk],
                pad=True, w_extra_tkns=False, device=self.device,
            )
            states = self._model.AbRep(ids).last_hidden_states.float().cpu().numpy()
            for (heavy, light), row in zip(chunk, states, strict=True):
                out.append((
                    row[: len(heavy)],
                    row[len(heavy) + 1 : len(heavy) + 1 + len(light)],
                ))
        return out

    def parent_recovery(self, heavy: str, light: str) -> float:
        """Share of positions where the model's top residue is the actual one.

        Checks weights, tokenisation and chain offsets at once: near 0.99 on a
        real antibody, near 0.05 if the token frame is wrong. No downstream
        number would reveal that.
        """
        lp_h, lp_l = self.log_probs(heavy, light)
        hits = sum(AMINO_ACIDS[i] == c for i, c in zip(lp_h.argmax(1), heavy, strict=True))
        hits += sum(AMINO_ACIDS[i] == c for i, c in zip(lp_l.argmax(1), light, strict=True))
        return hits / (len(heavy) + len(light))


@dataclass
class ESMC:
    """ESM-C general protein language model, for antigen sequences.

    An antibody model sees only antibody sequences, so an antigen needs a general
    one. ESM-C also exposes logits, which the antigen-side zero-shot arm needs.
    """

    checkpoint: str = "esmc_600m"
    device: str = "cpu"
    _model: object = None
    _alphabet: str = None

    def __post_init__(self) -> None:
        from esm.models.esmc import ESMC as _ESMC

        self._model = _ESMC.from_pretrained(self.checkpoint).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def encode(self, sequence: str, want_logits: bool = False):
        """-> ``(per_residue_embeddings, logits_or_None)``.

        Start and end tokens are stripped, so output ``i`` is residue ``i``.
        """
        from esm.sdk.api import ESMProtein, LogitsConfig

        tensor = self._model.encode(ESMProtein(sequence=sequence))
        output = self._model.logits(
            tensor, LogitsConfig(sequence=want_logits, return_embeddings=True)
        )
        embeddings = output.embeddings.float().cpu().numpy()[0, 1:-1]
        if embeddings.shape[0] != len(sequence):
            raise ValueError(
                f"ESM-C returned {embeddings.shape[0]} positions for {len(sequence)} residues"
            )
        logits = None
        if want_logits and output.logits.sequence is not None:
            logits = output.logits.sequence.float().cpu().numpy()[0, 1:-1]
        return embeddings, logits


def parse_tokens(muts: str) -> list[tuple[str, int, str, str]]:
    """Split a ``;``-joined mutation string into ``(chain, pos, from, to)``."""
    if not muts:
        return []
    out = []
    for token in muts.split(";"):
        chain, position, change = token.split(":")
        frm, to = change.split(">")
        out.append((chain, int(position), frm, to))
    return out


def llr_per_mutation(muts: str, lp_heavy: np.ndarray, lp_light: np.ndarray) -> np.ndarray:
    """Per-mutation log-likelihood ratios, via the wild-type marginal.

    The tables are the reference sequence's, so one pass serves all its variants.
    """
    values = []
    for chain, position, frm, to in parse_tokens(muts):
        table = lp_heavy if chain == "H" else lp_light
        if not 0 <= position < len(table):
            raise IndexError(f"position {position} outside the scored {chain} chain")
        values.append(float(table[position, _AA_INDEX[to]] - table[position, _AA_INDEX[frm]]))
    return np.asarray(values, dtype=float)


def aggregate_llr(values: np.ndarray) -> dict[str, float]:
    """Collapse per-mutation LLRs to the fixed columns both datasets share.

    ``absmax`` keeps the sign of the largest-magnitude value: the most surprising
    substitution, which a sum over many mutations hides.
    """
    if values.size == 0:
        return dict.fromkeys(("llr_sum", "llr_mean", "llr_min", "llr_max", "llr_absmax"), 0.0)
    return {
        "llr_sum": float(values.sum()),
        "llr_mean": float(values.mean()),
        "llr_min": float(values.min()),
        "llr_max": float(values.max()),
        "llr_absmax": float(values[np.argmax(np.abs(values))]),
    }
