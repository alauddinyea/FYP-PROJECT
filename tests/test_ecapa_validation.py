"""ECAPA validation tool (docs/sv_scope.md): synthetic embeddings only; no real audio or model."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from voice_auth.training import ecapa_validation as v

PROJECT = Path(__file__).resolve().parents[1]
DEMO_HOME = PROJECT.parent / "demo_home"


def fake_files(speakers, per=15):
    return {spk: [Path(f"X:/{spk}/{spk}-{i:04d}.flac") for i in range(per)] for spk in speakers}


def fake_embed_factory(separation=3.0, noise=1.0):
    """Each speaker has a random base direction; each file adds noise (deterministic per file name)."""
    def factory(config, settings):
        def embed(path: Path) -> np.ndarray:
            spk = path.parent.name
            base = np.random.default_rng(int("".join(c for c in spk if c.isdigit()) or 0)).normal(size=192)
            jitter = np.random.default_rng(abs(hash(path.name)) % (2 ** 32)).normal(size=192)
            x = separation * base / np.linalg.norm(base) * np.sqrt(192) + noise * jitter
            return x / np.linalg.norm(x)
        return embed
    return factory


@pytest.fixture
def home(tmp_path):
    if not (DEMO_HOME / "artifacts" / "speaker_ecapa.json").is_file():
        pytest.skip("demo home ECAPA selection not available")
    h = tmp_path / "home"
    (h / "artifacts").mkdir(parents=True)
    (h / "data").mkdir()
    shutil.copy2(DEMO_HOME / "artifacts" / "speaker_ecapa.json", h / "artifacts" / "speaker_ecapa.json")
    return h


def test_locked_constants_match_the_protocol():
    assert v.LIMITS == {"V1_far_max": 0.01, "V2_frr_max": 0.05, "V3_min_speakers": 20, "V3_min_genuine": 200}
    assert (v.N_ENROLL, v.N_TEST, v.SEED) == (3, 10, 20261127) and len(v.HELDOUT_SPEAKERS) == 20
    doc = (PROJECT / v.SCOPE_DOC).read_text(encoding="utf-8")
    assert all(spk in doc for spk in v.HELDOUT_SPEAKERS) and "**≤ 1.0%**" in doc and "**≤ 5.0%**" in doc


def test_heldout_speakers_were_never_scored_before():
    exp = PROJECT.parent / "experiments" / "speaker"
    trial_files = [exp / "librispeech_sv_20261124-203056" / "trials.csv", exp / "ecapa_sv_20261124-211402" / "trials.csv"]
    if not all(p.is_file() for p in trial_files):
        pytest.skip("earlier speaker experiments not available")
    used = set()
    for p in trial_files:
        t = pd.read_csv(p, dtype=str)
        used |= set(t["template"]) | set(t["test_speaker"])
    assert not used & set(v.HELDOUT_SPEAKERS)


def test_selection_is_deterministic_and_disjoint():
    files = fake_files(["121", "672"], per=20)
    a, excl = v.select(files, lambda p: not p.name.endswith("0003.flac"))
    b, _ = v.select(files, lambda p: not p.name.endswith("0003.flac"))
    assert a == b and not excl
    for sel in a.values():
        assert len(sel["enroll"]) == 3 and len(sel["test"]) == 10
        assert not set(sel["enroll"]) & set(sel["test"])
        assert all(not p.name.endswith("0003.flac") for p in sel["enroll"] + sel["test"])
    few, excl = v.select(fake_files(["8224"], per=12), lambda p: True)
    assert not few and "only 12" in excl["8224"]


def test_trials_and_metrics():
    files = fake_files(["1", "2", "3", "4"])
    sel, _ = v.select(files, lambda p: True)
    trials = v.make_trials(sel, fake_embed_factory()(None, None))
    assert len(trials) == 4 * 10 * 4 and trials["label"].sum() == 40
    m = v.evaluate(trials, 0.5)
    assert m["n_genuine"] == 40 and m["n_impostor"] == 120 and m["roc_auc"] > 0.99
    assert m["far"] == pytest.approx((trials.loc[trials.label == 0, "score"] >= 0.5).mean())
    c = v.criteria(m)
    assert not c["V3"]["pass"]  # only 4 speakers


def test_heldout_run_once_no_embeddings_saved(home, tmp_path):
    base = tmp_path / "runs"
    files = fake_files(v.HELDOUT_SPEAKERS)
    out = v.run_validation(home, v.SET_HELDOUT, base=base, files=files, embed_factory=fake_embed_factory(),
                           quality=lambda p: True, project=PROJECT)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    configured = json.loads((home / "artifacts" / "speaker_ecapa.json").read_text(encoding="utf-8"))["threshold"]
    assert m["threshold"] == configured and m["decides_readiness"]  # v1 validates the CONFIGURED threshold
    assert m["metrics"]["n_genuine"] == 200 and m["metrics"]["n_impostor"] == 3800
    assert set(m["criteria"]) == {"V1", "V2", "V3"} and m["criteria"]["V3"]["pass"]
    assert m["passed"] == all(c["pass"] for c in m["criteria"].values())
    assert sorted(p.name for p in out.iterdir()) == ["OUTPUT_SHA256.txt", "metrics.json", "run_info.json",
                                                    "sv_curves.png", "trials.csv"]
    assert set(pd.read_csv(out / "trials.csv").columns) == {"template_speaker", "test_speaker", "test_file",
                                                            "label", "score"}
    rec = v.build_record(out)
    assert rec["threshold"] == configured and rec["source"] != rec["calibration_source"]
    with pytest.raises(v.A01Error, match="already been run once"):
        v.run_validation(home, v.SET_HELDOUT, base=base, files=files, embed_factory=fake_embed_factory(),
                         quality=lambda p: True, project=PROJECT)


def test_heldout_requires_the_preregistered_speakers(home, tmp_path):
    with pytest.raises(v.SvError, match="pre-registered"):
        v.run_validation(home, v.SET_HELDOUT, base=tmp_path / "r", files=fake_files(["1", "2"]),
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)


def test_supplementary_run_never_decides(home, tmp_path):
    out = v.run_validation(home, v.SET_ASV, base=tmp_path / "r", files=fake_files([f"LA_00{79 + i}" for i in range(20)]),
                           embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert not m["decides_readiness"] and not m["passed"]
    with pytest.raises(v.SvError, match="held-out"):
        v.build_record(out)


def test_poor_separation_fails_far(home, tmp_path):
    out = v.run_validation(home, v.SET_HELDOUT, base=tmp_path / "r", files=fake_files(v.HELDOUT_SPEAKERS),
                           embed_factory=fake_embed_factory(separation=0.0), quality=lambda p: True, project=PROJECT)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert not m["passed"]


# ----------------------------------------------------------------------------- v2 (recalibration)
def test_v2_calibration_then_heldout2_uses_only_the_calibrated_threshold(home, tmp_path, monkeypatch):
    base = tmp_path / "r"
    cal = v.run_calibration(home, base=base, files=fake_files([str(i) for i in range(1, 41)]),
                            embed_factory=fake_embed_factory(separation=0.25), quality=lambda p: True, project=PROJECT)
    t = v.read_sv_calibration(cal)
    assert t["set"] == v.SET_CAL and t["n_speakers"] == 40 and t["n_genuine"] == 400
    assert t["threshold"] == round(t["threshold_raw"], 4) and t["threshold"] != 0.606
    speakers = [str(1000 + i) for i in range(40)]
    monkeypatch.setattr(v, "heldout2_speakers", lambda root=None: speakers)
    with pytest.raises(v.SvError, match="--calibration"):
        v.run_validation(home, v.SET_HELDOUT2, base=base, files=fake_files(speakers),
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    with pytest.raises(v.SvError, match="40 pre-registered"):
        v.run_validation(home, v.SET_HELDOUT2, base=base, files=fake_files(speakers[:39]), calibration=cal,
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    out = v.run_validation(home, v.SET_HELDOUT2, base=base, files=fake_files(speakers), calibration=cal,
                           embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["threshold"] == t["threshold"] and m["decides_readiness"] and m["scope_version"] == "2.0"
    assert m["metrics"]["n_genuine"] == 400 and m["metrics"]["n_impostor"] == 15600
    rec = v.build_record(out)
    assert rec["source"] == "librispeech_train_clean_100_heldout40" and rec["calibration_run"] == str(cal)
    with pytest.raises(v.A01Error, match="already been run once"):
        v.run_validation(home, v.SET_HELDOUT2, base=base, files=fake_files(speakers), calibration=cal,
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)


def test_tampered_calibration_is_refused(home, tmp_path):
    cal = v.run_calibration(home, base=tmp_path / "r", files=fake_files([str(i) for i in range(1, 6)]),
                            embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    d = json.loads((cal / "threshold.json").read_text(encoding="utf-8"))
    d["threshold"] = 0.1
    (cal / "threshold.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(v.A01Error, match="modified"):
        v.read_sv_calibration(cal)


@pytest.mark.skipif(not (v.TRAIN100_ROOT.parent / "SPEAKERS.TXT").is_file(), reason="train-clean-100 not available")
def test_heldout2_draw_is_fixed_balanced_and_disjoint():
    h = v.heldout2_speakers()
    assert h == v.heldout2_speakers() and len(set(h)) == 40
    g = v.librispeech_gender(v.TRAIN100_ROOT)
    assert sum(g[x] == "F" for x in h) == 20 and sum(g[x] == "M" for x in h) == 20
    assert not set(h) & set(v.testclean_speakers())
    assert all((v.TRAIN100_ROOT / x).is_dir() for x in h)


# ----------------------------------------------------------------------------- v3 (fixed-FAR point)
def test_far_point_threshold_never_exceeds_target():
    rng = np.random.default_rng(3)
    for n in (999, 1000, 15600, 31200):
        x = rng.normal(0.1, 0.12, n)
        t = v.far_point_threshold(x)
        assert (x >= t).mean() <= 0.001 and t == round(t, 4)
        assert (x >= t - 0.0001 - 1e-9).mean() > 0.001 or (x >= t).sum() == int(np.floor(0.001 * n))


def test_v3_pipeline_from_verified_v2_runs(home, tmp_path, monkeypatch):
    base = tmp_path / "r"
    cal = v.run_calibration(home, base=base, files=fake_files([str(i) for i in range(1, 41)]),
                            embed_factory=fake_embed_factory(separation=0.25), quality=lambda p: True, project=PROJECT)
    s2 = [str(1000 + i) for i in range(40)]
    s3 = [str(2000 + i) for i in range(40)]
    monkeypatch.setattr(v, "heldout2_speakers", lambda root=None: s2)
    monkeypatch.setattr(v, "heldout3_speakers", lambda root=None: s3)
    h2 = v.run_validation(home, v.SET_HELDOUT2, base=base, files=fake_files(s2), calibration=cal,
                          embed_factory=fake_embed_factory(separation=0.25), quality=lambda p: True, project=PROJECT)
    cal3 = v.run_calibration_v3(cal, h2, base=base, project=PROJECT)
    t3 = v.read_sv_calibration(cal3)
    pooled = pd.concat([pd.read_csv(cal / "trials.csv"), pd.read_csv(h2 / "trials.csv")])
    imp = pooled.loc[pooled.label == 0, "score"].to_numpy()
    assert t3["set"] == v.SET_CAL3 and t3["n_genuine"] == 800 and (imp >= t3["threshold"]).mean() <= 0.001
    with pytest.raises(v.SvError, match="sv_pooled80_calibration threshold"):
        v.run_validation(home, v.SET_HELDOUT3, base=base, files=fake_files(s3), calibration=cal,
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    with pytest.raises(v.A01Error):  # swapped runs: refused (not a CAL-SV threshold output)
        v.run_calibration_v3(h2, cal, base=base, project=PROJECT)
    out = v.run_validation(home, v.SET_HELDOUT3, base=base, files=fake_files(s3), calibration=cal3,
                           embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["threshold"] == t3["threshold"] and m["scope_version"] == "3.0" and m["decides_readiness"]
    assert v.build_record(out)["source"] == "librispeech_train_clean_100_heldout40_v3"
    with pytest.raises(v.A01Error, match="already been run once"):
        v.run_validation(home, v.SET_HELDOUT3, base=base, files=fake_files(s3), calibration=cal3,
                         embed_factory=fake_embed_factory(), quality=lambda p: True, project=PROJECT)


@pytest.mark.skipif(not (v.TRAIN100_ROOT.parent / "SPEAKERS.TXT").is_file(), reason="train-clean-100 not available")
def test_heldout3_draw_is_fixed_balanced_and_unused():
    h3 = v.heldout3_speakers()
    g = v.librispeech_gender(v.TRAIN100_ROOT)
    assert h3 == v.heldout3_speakers() and len(set(h3)) == 40
    assert sum(g[x] == "F" for x in h3) == 20
    assert not set(h3) & set(v.heldout2_speakers()) and not set(h3) & set(v.testclean_speakers())
