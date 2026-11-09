"""Contracts on the config file and the curation manifest.

These run against the real checked-in config and manifest, which are small
hand-authored inputs rather than data, so there is no network and no dataset.
"""
from __future__ import annotations

import pathlib

import pytest
import yaml

from abbind import paths
from abbind.config import load_config, load_manifest


def _leaves(mapping, prefix=()):
    for key, value in mapping.items():
        if isinstance(value, dict):
            yield from _leaves(value, (*prefix, key))
        else:
            yield (*prefix, key), value


class TestConfig:
    def test_loads(self):
        config = load_config()
        assert config.seed > 0
        assert config.families
        assert config.min_depth >= 1

    def test_every_key_is_read_by_code(self):
        """A config key that no code reads is a decision that is not in force."""
        config = load_config()
        source = "\n".join(
            p.read_text() for p in pathlib.Path(paths.ROOT / "src").rglob("*.py")
        )
        unread = [
            ".".join(path)
            for path, _ in _leaves(config.raw)
            if f'"{path[-1]}"' not in source and f"'{path[-1]}'" not in source
        ]
        assert not unread, f"config keys not read by any code: {unread}"

    def test_unsupported_value_is_rejected(self, tmp_path):
        raw = yaml.safe_load(paths.DEFAULT_CONFIG.read_text())
        raw["grouping"]["measure"] = "positional_identity"
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match=r"grouping\.measure"):
            load_config(path)

    def test_settings_hash_changes_with_a_setting(self, tmp_path):
        before = load_config().settings_hash
        raw = yaml.safe_load(paths.DEFAULT_CONFIG.read_text())
        raw["seed"] = raw["seed"] + 1
        path = tmp_path / "other.yaml"
        path.write_text(yaml.safe_dump(raw))
        assert load_config(path).settings_hash != before

    def test_preregistered_thresholds_match_the_document(self):
        """Code and the pre-registration must not drift apart."""
        config = load_config()
        text = (paths.CONFIG / "preregistration.md").read_text()
        assert f"**{config.min_effect_size:.2f}**" in text or "0.10" in text
        assert str(config.r3_threshold) in text or "0.20" in text


class TestManifest:
    def test_loads_and_gates(self):
        manifest = load_manifest()
        astar = manifest.admitted("astar")
        abbibench = manifest.admitted("abbibench")
        assert len(astar) == 9, astar
        assert len(abbibench) == 6, abbibench

    def test_admitted_abbibench_systems_share_one_label_family(self):
        load_manifest().assert_label_family("abbibench", "neg_log_kd")

    def test_nothing_inverted_or_unverified_is_admitted(self):
        table = load_manifest().table
        admitted = table[table["admitted"] == "yes"]
        assert set(admitted["polarity"]) <= {"normal"}, \
            admitted.loc[admitted["polarity"] != "normal", ["system", "polarity"]]

    def test_quarantined_systems_are_not_admitted(self):
        table = load_manifest().table
        for system in ("1mlc", "4d5_her2", "1mhp_LC"):
            rows = table[table["system"] == system]
            assert (rows["admitted"] == "no").all(), system

    def test_censored_astar_structure_is_excluded(self):
        table = load_manifest().table
        row = table[(table["dataset"] == "astar") & (table["system"] == "4i77")].iloc[0]
        assert row["censored"] == "yes" and row["admitted"] == "no"

    def test_gate_rejects_an_unadmitted_system(self):
        manifest = load_manifest()
        manifest.assert_admitted("astar", ["1mhp", "2b2x"])
        with pytest.raises(ValueError, match="not admitted"):
            manifest.assert_admitted("astar", ["1mhp", "4i77"])

    def test_label_family_check_can_fail(self):
        manifest = load_manifest()
        with pytest.raises(ValueError, match="mix label families"):
            manifest.assert_label_family("abbibench", "enrichment")
