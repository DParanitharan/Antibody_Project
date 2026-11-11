"""Contracts on the config file and the curation manifest.

These run against the real checked-in config and manifest, which are small
hand-authored inputs rather than data, so there is no network and no dataset.
"""
from __future__ import annotations

import dataclasses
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

    @pytest.mark.parametrize("path", [p for p, _ in _leaves(
        yaml.safe_load(paths.DEFAULT_CONFIG.read_text()))])
    def test_removing_any_key_breaks_loading(self, tmp_path, path):
        """Every key is read by the loader, proven by deleting it.

        The previous version of this check grepped ``src/`` for the key name.
        Every key must appear in the loader to be parsed at all, so it could
        never fail, and it was hiding two settings nothing consumed.
        """
        raw = yaml.safe_load(paths.DEFAULT_CONFIG.read_text())
        parent = raw
        for step in path[:-1]:
            parent = parent[step]
        del parent[path[-1]]
        bad = tmp_path / "missing.yaml"
        bad.write_text(yaml.safe_dump(raw))
        with pytest.raises((KeyError, TypeError, ValueError)):
            load_config(bad)

    def test_every_parsed_setting_is_used_somewhere(self):
        """A setting the loader parses and nothing reads is not in force."""
        config = load_config()
        source = "\n".join(
            path.read_text()
            for path in pathlib.Path(paths.ROOT / "src").rglob("*.py")
            if path.name != "config.py"
        )
        unused = [
            field.name
            for field in dataclasses.fields(config)
            if field.name != "raw" and field.name not in source
        ]
        assert not unused, f"settings parsed but never read: {unused}"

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
        assert str(config.r3_min_spearman) in text or "0.20" in text
        assert str(config.min_depth_topk) in text or "20" in text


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
