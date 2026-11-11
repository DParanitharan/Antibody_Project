"""Data-contract and validation tests. Tiny synthetic fixtures, no network, no real data.

Every validation check gets a test proving it *can* fail: a check nobody has
seen fail is not known to work.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from abbind import artifacts
from abbind.data import astar, grouping, structures
from abbind.features import assemble


def _row(condition="H:10A>V", vh=None, vl=None, **over):
    vh = vh or "QVQLVQSGAEVKKPGSSVKVSCKASWGQGTTVTVSSAAA"
    vl = vl or "QSALTQPASVSGSPGQSITISCTGTFGTGTKVTVLAAA"
    base = {
        "ID": 1, "PDB": "test", "Condition": condition, "Affinity": 1e-9,
        "VH_Seq": vh, "VL_Seq": vl, "Epitope_Seq": "AAAA",
        "VH_Pos": "[(5, 8), (12, 15), (20, 25)]",
        "VL_Pos": "[(5, 8), (12, 15), (20, 24)]",
        "Epitope_Pos": "[(1, 4)]", "Hchain": "H", "Lchain": "L",
        "antigen_chain": "A", "Heavy_True_Epitopes_Pos": "[(1, 4)]",
        "Light_True_Epitopes_Pos": "[(1, 4)]",
    }
    base.update(over)
    return base


class TestConditionParsing:
    def test_comma_is_the_multi_mutation_separator(self):
        assert len(astar.parse_condition("H:A10V,L:T20K")) == 2

    def test_semicolon_is_rejected(self):
        # A semicolon would silently parse as one unreadable token if the
        # separator assumption were wrong, so it must raise instead.
        with pytest.raises(ValueError):
            astar.parse_condition("H:A10V;L:T20K")

    def test_malformed_token_raises(self):
        with pytest.raises(ValueError):
            astar.parse_condition("not-a-token")

    def test_chain_letters_come_from_the_row_not_from_H_L(self):
        row = pd.Series({"Hchain": "B", "Lchain": "A", "antigen_chain": "E"})
        assert astar.side_of("B", row) == "H"
        assert astar.side_of("A", row) == "L"
        assert astar.side_of("E", row) == "Ag"
        assert astar.side_of("H", row) == "?"


class TestMutantSequenceFrame:
    """`Condition` position p is 1-based into the *mutant* sequence: seq[p-1] == to."""

    def test_resolves_when_the_frame_holds(self):
        vh = list("QVQLVQSGAEVKKPGSSVKVSCKASWGQGTTVTVSSAAA")
        vh[9] = "V"  # position 10, 1-based
        frame = pd.DataFrame([_row("H:A10V", vh="".join(vh))])
        resolved, rejected = astar.resolve(frame, fr4_length=3)
        assert len(rejected) == 0
        assert resolved.loc[0, "muts"] == "H:9:A>V"
        assert resolved.loc[0, "vh_wt"][9] == "A"

    def test_rejects_when_the_to_residue_is_absent(self):
        # The sequence carries A at position 10, but the token claims V.
        frame = pd.DataFrame([_row("H:A10V")])
        resolved, rejected = astar.resolve(frame, fr4_length=3)
        assert len(resolved) == 0 and len(rejected) == 1
        assert "expected 'V'" in rejected.loc[0, "reason"]

    def test_out_of_range_position_is_rejected(self):
        frame = pd.DataFrame([_row("H:A999V")])
        _, rejected = astar.resolve(frame, fr4_length=3)
        assert "out of range" in rejected.loc[0, "reason"]

    def test_inconsistent_wild_type_raises(self):
        template = "QVQLVQSGAEVKKPGSSVKVSCKASWGQGTTVTVSSAAA"
        a = list(template)
        a[9] = "V"
        b = list(template)
        b[9] = "V"
        b[3] = "W"
        frame = pd.DataFrame([
            _row("H:A10V", vh="".join(a)),
            _row("H:A10V", vh="".join(b)),
        ])
        with pytest.raises(ValueError, match="wild type"):
            astar.resolve(frame, fr4_length=3)


class TestSchemaGuards:
    def test_unexpected_columns_raise(self, tmp_path):
        bad = pd.DataFrame([{"PDB": "x"}])
        path = tmp_path / "bad.xlsx"
        bad.to_excel(path, index=False)
        with pytest.raises(ValueError, match="unexpected columns"):
            astar.load_raw(path)

    def test_nonpositive_affinity_raises(self, tmp_path):
        frame = pd.DataFrame([_row(), _row()])
        frame.loc[0, "Affinity"] = 0.0
        path = tmp_path / "zero.xlsx"
        frame.to_excel(path, index=False)
        with pytest.raises(ValueError, match="strictly positive"):
            astar.load_raw(path)


class TestNoiseFloorAndCensoring:
    def test_copies_and_replicates_are_separated(self):
        resolved = pd.DataFrame({
            "pdb": ["a"] * 4,
            "condition": ["m1", "m1", "m2", "m2"],
            "pkd": [9.0, 9.0, 8.0, 8.5],        # m1 agrees exactly, m2 disagrees
            "affinity_molar": [1e-9] * 4,
        })
        out = astar.noise_floor(resolved)
        assert out["duplicate_keys"] == 2
        assert out["agreeing_keys"] == 1 and out["conflicting_keys"] == 1
        # Pooling only the disagreeing key gives a larger estimate than pooling both.
        assert out["replicate_sd_conflicting_only"] > out["replicate_sd_all_duplicates"]

    def test_detection_ceiling_is_flagged(self):
        resolved = pd.DataFrame({
            "pdb": ["a"] * 10,
            "condition": [f"m{i}" for i in range(10)],
            "pkd": [11.0] * 5 + [8.0, 8.1, 8.2, 8.3, 8.4],
            "affinity_molar": [1e-11] * 5 + [1e-8, 9e-9, 8e-9, 7e-9, 6e-9],
        })
        assert astar.censored_structures(resolved, 0.25) == {"a": 0.5}

    def test_clean_structure_is_not_flagged(self):
        resolved = pd.DataFrame({
            "pdb": ["a"] * 10,
            "condition": [f"m{i}" for i in range(10)],
            "pkd": np.linspace(8, 9, 10),
            "affinity_molar": np.linspace(1e-9, 9e-9, 10),
        })
        assert astar.censored_structures(resolved, 0.25) == {}

    def test_collapse_averages_and_is_idempotent(self):
        resolved = pd.DataFrame({
            "pdb": ["a", "a"], "condition": ["m", "m"],
            "pkd": [8.0, 9.0], "affinity_molar": [1e-8, 1e-9],
        })
        once = astar.collapse_duplicates(resolved)
        assert len(once) == 1 and once.loc[0, "pkd"] == 8.5
        twice = astar.collapse_duplicates(once)
        pd.testing.assert_frame_equal(once, twice)


class TestGrouping:
    def test_kmer_jaccard_survives_a_shift_where_positional_identity_fails(self):
        left = "ABCDEFGHIJKLMNOP"
        right = "XABCDEFGHIJKLMNOP"      # one insertion at the front
        positional = np.mean([a == b for a, b in zip(left, right, strict=False)])
        assert positional < 0.2
        assert grouping.jaccard(left, right, 3) > 0.8

    def test_single_linkage_is_transitive(self):
        groups = grouping.cluster({"a": "AAAAAA", "b": "AAAAAA", "c": "TTTTTT"}, 3, 0.8)
        assert groups["a"] == groups["b"] != groups["c"]

    def test_duplicate_measurement_tables_found_by_label_overlap(self):
        resolved = pd.DataFrame({
            "pdb": ["a"] * 5 + ["b"] * 5 + ["c"] * 5,
            "pkd": [*[1.0, 2, 3, 4, 5], *[1.0, 2, 3, 4, 5], *[10.0, 11, 12, 13, 14]],
        })
        assert grouping.duplicate_measurement_tables(resolved, 0.8) == [("a", "b")]

    def test_fold_leak_assertion_can_fail(self):
        grouping.assert_no_group_straddles_folds(["g1", "g1", "g2"], [0, 0, 1])
        with pytest.raises(AssertionError, match="leaks"):
            grouping.assert_no_group_straddles_folds(["g1", "g1"], [0, 1])


class TestImputation:
    def test_fill_is_counted_flagged_and_reported(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
        out, stats, report = assemble.impute(frame)
        assert out["a__missing"].tolist() == [0.0, 1.0, 0.0]
        assert report.loc[0, "n_missing"] == 1
        assert stats["a"] == 2.0
        assert not out.isna().any().any()

    def test_statistics_can_be_supplied_so_test_rows_use_train_fills(self):
        train = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        _, stats, _ = assemble.impute(train)
        test = pd.DataFrame({"a": [np.nan, np.nan]})
        out, _, _ = assemble.impute(test, stats)
        assert out["a"].tolist() == [2.0, 2.0]

    def test_infinities_are_treated_as_missing(self):
        out, _, report = assemble.impute(pd.DataFrame({"a": [1.0, np.inf, 3.0]}))
        assert report.loc[0, "n_missing"] == 1
        assert np.isfinite(out["a"]).all()


class TestConstantColumns:
    def test_within_group_constant_column_is_dropped(self):
        frame = pd.DataFrame({"varies": [1.0, 2.0, 1.0, 2.0], "constant": [5.0, 5.0, 9.0, 9.0]})
        kept, dropped = assemble.drop_constant(frame, ["a", "a", "b", "b"])
        assert dropped == ["constant"] and list(kept.columns) == ["varies"]


def test_polarity_verdict_never_calls_a_positive_reading_inverted():
    """A designed library reads positive; that marks the instrument unusable.

    Reading it as inversion would flip real labels, which is how `aayl49_ML`
    and `5a12_vegf` were first mis-filed.
    """
    from abbind.data.abbibench import _polarity_verdict

    assert _polarity_verdict(-0.37, -1.0) == "normal"
    assert _polarity_verdict(0.234, -0.125) == "inapplicable_designed_library"
    assert _polarity_verdict(0.417, 0.976) == "inapplicable_designed_library"
    # A flat rho with a rising bin trend is still the design signature.
    assert _polarity_verdict(0.01, 0.9) == "inapplicable_designed_library"
    assert _polarity_verdict(0.013, float("nan")) == "flat"
    assert _polarity_verdict(float("nan"), float("nan")) == "undefined"


def test_available_systems_strips_both_csv_suffixes(tmp_path, monkeypatch):
    from abbind import paths as paths_module
    from abbind.data import abbibench

    for name in ("4fqi_h1_benchmarking_data.csv",
                 "4d5_her2_benchmarking_data_trimmed.csv",
                 "notes.txt"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(paths_module, "ABBIBENCH_AFFINITY", tmp_path)
    monkeypatch.setattr(abbibench.paths, "ABBIBENCH_AFFINITY", tmp_path)
    assert abbibench.available_systems() == ["4d5_her2", "4fqi_h1"]


def _antigen_row(condition: str, epitope: str) -> pd.Series:
    return pd.Series({
        "PDB": "9xxx", "Condition": condition, "Affinity": 1e-9,
        "Epitope_Seq": epitope, "VH_Seq": "QVQ", "VL_Seq": "DIQ",
        "Hchain": "H", "Lchain": "L", "antigen_chain": "A",
    })


def test_resolve_antigen_reverses_the_mutation_onto_the_wild_type():
    from abbind.data.astar import resolve_antigen

    # Epitope_Seq holds the MUTANT, so position 2 reads V and reverts to A.
    frame = pd.DataFrame([_antigen_row("A:A2V", "MVKLE")])
    resolved, rejected = resolve_antigen(frame)
    assert rejected.empty
    assert resolved.loc[0, "antigen_mut"] == "MVKLE"
    assert resolved.loc[0, "antigen_wt"] == "MAKLE"
    assert resolved.loc[0, "muts"] == "Ag:1:A>V"


def test_resolve_antigen_rejects_a_token_that_does_not_match_the_sequence():
    """The frame check must be able to fail, or it is not a check."""
    from abbind.data.astar import resolve_antigen

    frame = pd.DataFrame([_antigen_row("A:A2W", "MVKLE")])
    resolved, rejected = resolve_antigen(frame)
    assert resolved.empty and len(rejected) == 1
    assert "expected 'W'" in rejected.loc[0, "reason"]

    out_of_range = pd.DataFrame([_antigen_row("A:A99V", "MVKLE")])
    _, rejected = resolve_antigen(out_of_range)
    assert "outside the epitope" in rejected.loc[0, "reason"]


def test_antigen_log_prob_table_selects_twenty_columns_and_normalises():
    """Reads column ids from the real tokenizer, so it needs ESM-C installed."""
    pytest.importorskip("esm", reason="heavy pin, deliberately absent in CI")
    from abbind.features import antigen

    rng = np.random.default_rng(0)
    logits = rng.standard_normal((7, 33))
    table = antigen.log_prob_table(logits)
    assert table.shape == (7, 20)
    # log_softmax runs over the whole vocabulary, so the 20 residues sum to <= 1.
    mass = np.exp(table).sum(axis=1)
    assert np.all(mass <= 1.0 + 1e-9) and np.all(mass > 0)
    # Column order must follow AMINO_ACIDS, not the raw vocabulary order.
    assert len(set(antigen._aa_columns())) == 20


def test_arms_accepts_a_replacement_base():
    from abbind.features.assemble import arms

    spec = arms(("local_delta",), base_blocks=("substitution", "composition"))
    assert spec["tabular"] == ["substitution", "composition"]
    assert "contacts" not in spec["tabular+llr"] and "cdr" not in spec["tabular+llr"]
    assert len(spec) == len(arms(("local_delta",)))


# The modules CI can import, given that CI deliberately omits the heavy pins.
_TORCH_FREE = (
    "abbind.mutations", "abbind.splits", "abbind.metrics", "abbind.models",
    "abbind.report", "abbind.data.astar", "abbind.data.grouping",
    "abbind.features.assemble", "abbind.features.chemistry",
    "abbind.features.composition", "abbind.features.structure",
    "abbind.features.substitution",
)

_BLOCKER = """
import sys


class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {{"torch", "esm", "ablang2"}}:
            raise ModuleNotFoundError("blocked: " + name, name=name)
        return None


sys.meta_path.insert(0, Block())
import importlib
for module in {modules!r}:
    importlib.import_module(module)
"""


def _import_without_torch(modules) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER.format(modules=tuple(modules))],
        capture_output=True, text=True, check=False,
    )


def test_the_token_layer_imports_without_torch():
    """CI installs no torch, so importing a mutation token must not need one."""
    result = _import_without_torch(_TORCH_FREE)
    assert result.returncode == 0, result.stderr


def test_the_blocker_really_blocks():
    """The guard above is only meaningful if it can fail."""
    result = _import_without_torch(("abbind.plm",))
    assert result.returncode != 0
    assert "blocked: torch" in result.stderr


class TestCensoringPurgeIsShared:
    """One implementation, so the antigen arm cannot be gated differently."""

    def _frame(self):
        # 10 of 24 rows pinned at the tightest value, the 4i77 signature.
        pinned = [1e-11] * 10 + [10 ** -(9 + i / 20) for i in range(14)]
        clean = [10 ** -(9 + i / 20) for i in range(12)]
        return pd.DataFrame({
            "pdb": ["pinned"] * 24 + ["clean"] * 12,
            "affinity_molar": pinned + clean,
            "pkd": [-np.log10(v) for v in pinned + clean],
        })

    def test_a_detection_ceiling_is_purged_and_named(self):
        kept, flagged = astar.purge_censored(self._frame(), 0.25)
        assert set(flagged) == {"pinned"}
        assert (kept["pdb"] == "pinned").sum() == 14
        assert (kept["pdb"] == "clean").sum() == 12

    def test_a_clean_structure_keeps_every_row(self):
        frame = self._frame()
        frame = frame[frame["pdb"] == "clean"]
        kept, flagged = astar.purge_censored(frame, 0.25)
        assert not flagged and len(kept) == len(frame)

    def test_the_purge_can_fail_to_fire_when_the_threshold_is_raised(self):
        _, flagged = astar.purge_censored(self._frame(), 0.95)
        assert not flagged


class TestAntigenSideGrouping:
    """Accessions are not independent units; the antigen arm must cluster too."""

    def test_a_shared_antigen_collapses_several_accessions_into_one_group(self):
        lysozyme = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR"
        other = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNI"
        sequences = {"1dqj": lysozyme, "1vfb": lysozyme, "3hfm": lysozyme,
                     "5c6t": other}
        clusters = grouping.cluster(sequences, 5, 0.80)
        assert len({clusters["1dqj"], clusters["1vfb"], clusters["3hfm"]}) == 1
        assert clusters["5c6t"] != clusters["1dqj"]
        assert len(set(clusters.values())) == 2

    def test_unrelated_antigens_stay_apart(self):
        sequences = {"a": "ACDEFGHIKLMNPQRSTVWY" * 3, "b": "WYTVSRQPNMLKIHGFEDCA" * 3}
        assert len(set(grouping.cluster(sequences, 5, 0.80).values())) == 2


class TestProvenanceStamp:
    def test_every_table_can_name_its_code_and_data(self):
        stamp = artifacts.run_stamp("abc123", folds=3)
        assert stamp["settings_hash"] == "abc123"
        assert stamp["folds"] == 3
        assert set(stamp) >= {"settings_hash", "commit", "branch", "raw_data_hash"}
        assert stamp["raw_data_hash"]

    def test_the_stamp_reaches_the_file_as_columns(self, tmp_path):
        target = artifacts.write_table(
            pd.DataFrame({"x": [1, 2]}), tmp_path / "t.csv",
            artifacts.run_stamp("abc123"))
        written = pd.read_csv(target)
        assert (written["commit"] == artifacts.head_commit()[0]).all()
        assert (written["settings_hash"] == "abc123").all()

    def test_an_atomic_write_leaves_nothing_behind_when_it_fails(self, tmp_path):
        def explode(path):
            path.write_text("partial")
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            artifacts.atomic_write(tmp_path / "out.csv", explode)
        assert not (tmp_path / "out.csv").exists()
        assert list(tmp_path.iterdir()) == []


class TestStructureFetchValidatesItsInput:
    def test_a_four_character_accession_is_required(self):
        for bad in ("../etc/passwd", "1mhp/../x", "", "toolong", "1m hp"):
            with pytest.raises(ValueError, match="not a PDB accession"):
                structures.fetch_pdb(bad)

    def test_a_cached_structure_is_returned_without_a_download(self, tmp_path):
        (tmp_path / "1abc.pdb").write_text("HEADER\n")
        assert structures.fetch_pdb("1abc", cache=tmp_path).name == "1abc.pdb"
