"""Tests for the anti-spoofing CNN, training, inference and readiness gating.

Synthetic data only: "bona fide" = full-band synthetic voice, "spoof" = the
same signal band-limited to 3 kHz. A model passing these tests can learn a
separable pattern; this says NOTHING about real anti-spoofing performance.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from tests.conftest import SR, synth_spoof, synth_voice
from voice_auth.audio.preprocessing import preprocess
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.features.mfcc_extractor import antispoof_features, sliding_windows
from voice_auth.models.antispoof_model import (
    BN_MOMENTUM,
    CONFIG_FILE,
    MIN_SCORE_SPREAD,
    MODEL_FILE,
    MODEL_NAME,
    STATUS_COLLAPSED,
    AntiSpoofDetector,
    ModelNotReadyError,
    build_cnn,
    build_lcnn,
    build_model,
    collapse_problem,
    feature_settings,
    max_feature_map,
    save_model,
    score_diagnostics,
)
from voice_auth.models.model_manager import MAX_ANTISPOOF_EVAL_EER, ModelManager
from voice_auth.training.train_antispoof import Split, class_weights, train_model

N_PER_CLASS = 40


def _features(settings: Settings, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    from voice_auth.features.mfcc_extractor import fix_frames

    feats, labels = [], []
    for i in range(N_PER_CLASS):
        f0 = 90 + 5 * i
        for label, audio in ((1, synth_voice(f0=f0, seed=i)), (0, synth_spoof(f0=f0, seed=i))):
            signal = preprocess(audio, SR, settings).signal
            feats.append(fix_frames(antispoof_features(signal, SR, settings), n_frames))
            labels.append(label)
    return np.stack(feats).astype(np.float16), np.array(labels)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train once on synthetic data and share the model across tests."""
    settings = Settings(antispoof_frames=200)
    features, labels = _features(settings, settings.antispoof_frames)
    rng = np.random.default_rng(0)
    order = rng.permutation(labels.size)
    train_idx, dev_idx = np.sort(order[:60]), np.sort(order[60:])
    out = tmp_path_factory.mktemp("artifacts")
    outcome = train_model(
        Split(features, labels, train_idx), Split(features, labels, dev_idx), settings,
        out / "antispoof", "vtest", epochs=12, batch_size=16, patience=6, seed=1,
        training_info={"dataset": "synthetic"},
    )
    return settings, outcome, out


# ------------------------------------------------------------- architecture
def test_cnn_shape_and_size():
    model = build_cnn(60, 400)
    assert model.output_shape == (None, 1)
    assert model.count_params() < 150_000


def test_cnn_batchnorm_momentum():
    from keras import layers

    bn = [layer for layer in build_cnn(60, 400).layers if isinstance(layer, layers.BatchNormalization)]
    assert len(bn) == 4 and all(layer.momentum == BN_MOMENTUM == 0.9 for layer in bn)


def test_max_feature_map_keeps_the_larger_half():
    x = np.random.default_rng(0).standard_normal((2, 3, 5, 8)).astype(np.float32)
    out = np.asarray(max_feature_map()()(x))
    assert out.shape == (2, 3, 5, 4)
    assert np.array_equal(out, np.maximum(x[..., :4], x[..., 4:]))
    with pytest.raises(ValueError, match="even channel count"):
        max_feature_map()()(x[..., :3])


def test_lcnn_shape_size_and_outputs():
    from keras import layers

    model = build_lcnn(60, 400)
    assert model.input_shape == (None, 60, 400, 1) and model.output_shape == (None, 1)
    assert 20_000 < model.count_params() < 150_000
    kinds = [type(layer).__name__ for layer in model.layers]
    assert kinds.count("MaxFeatureMap") == 7 and "ReLU" not in kinds
    bn = [layer for layer in model.layers if isinstance(layer, layers.BatchNormalization)]
    assert len(bn) == 3 and all(layer.momentum == BN_MOMENTUM for layer in bn)
    convs = [layer for layer in model.layers if isinstance(layer, layers.Conv2D)]
    assert len(convs) == 7 and all(layer.kernel_regularizer is not None for layer in convs)
    (dropout,) = [layer for layer in model.layers if isinstance(layer, layers.Dropout)]
    assert dropout.rate == 0.5
    assert float(model.optimizer.learning_rate) == pytest.approx(3e-4)
    x = np.random.default_rng(1).standard_normal((4, 60, 400, 1)).astype(np.float32)
    scores = model.predict(x, verbose=0)
    assert scores.shape == (4, 1) and np.all((scores >= 0) & (scores <= 1))


def test_build_model_dispatch():
    assert build_model("cnn", 60, 400).count_params() == build_cnn(60, 400).count_params()
    assert build_model("lcnn", 60, 400).count_params() == build_lcnn(60, 400).count_params()
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("resnet", 60, 400)


def test_lcnn_saves_and_loads_with_identical_scores(tmp_path):
    """Untrained weights are enough to check that the custom layer survives saving."""
    settings = Settings(antispoof_frames=200)
    model = build_lcnn(60, 200)
    config = {"version": "vlcnn", "status": "trained", "architecture": "lcnn",
              "feature_settings": feature_settings(settings),
              "norm_mean": [0.0] * 60, "norm_std": [1.0] * 60}
    save_model(model, tmp_path / "vlcnn", config)
    detector = AntiSpoofDetector.load(tmp_path / "vlcnn", settings)
    x = np.random.default_rng(2).standard_normal((3, 60, 200, 1)).astype(np.float32)
    assert np.allclose(detector.model.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-6)
    features = np.random.default_rng(3).standard_normal((60, 450)).astype(np.float32)
    assert detector.score_many([features])[0] == pytest.approx(detector.score_features(features)[0])


def test_score_diagnostics_detects_collapse():
    rng = np.random.default_rng(0)
    collapsed = score_diagnostics(0.10 + 0.01 * rng.standard_normal(3000))  # like the real trial
    assert collapsed["spread"] < MIN_SCORE_SPREAD
    assert "collapsed" in collapse_problem(collapsed)
    assert collapse_problem(score_diagnostics(np.full(50, 0.5))) is not None
    assert collapse_problem(score_diagnostics([])) is not None
    spread = score_diagnostics(np.concatenate([rng.uniform(0.0, 0.3, 900), rng.uniform(0.6, 1.0, 100)]))
    assert spread["spread"] >= MIN_SCORE_SPREAD and collapse_problem(spread) is None


def test_sliding_windows():
    short = np.ones((3, 50), np.float32)
    assert sliding_windows(short, 100).shape == (1, 3, 100)
    long = np.arange(3 * 250, dtype=np.float32).reshape(3, 250)
    windows = sliding_windows(long, 100)
    assert windows.shape[1:] == (3, 100)
    assert windows[-1][0, -1] == long[0, -1]  # last window reaches the end


def test_class_weights_balance_classes():
    w = class_weights(np.array([0] * 90 + [1] * 10))
    assert w[1] == pytest.approx(5.0) and w[0] == pytest.approx(100 / 180)
    with pytest.raises(ValueError):
        class_weights(np.zeros(5))


# ----------------------------------------------------------------- training
def test_training_writes_artifacts(trained):
    _, outcome, _ = trained
    for name in (MODEL_FILE, CONFIG_FILE, "history.csv", "dev_metrics.json",
                 "training_history.png", "dev_confusion.png", "dev_scores.png"):
        assert (outcome.model_dir / name).is_file(), name
    config = json.loads((outcome.model_dir / CONFIG_FILE).read_text())
    assert config["status"] == "trained"
    assert len(config["norm_mean"]) == 60
    assert config["training"]["dataset"] == "synthetic"
    assert config["training"]["epochs_run"] == outcome.epochs_run
    assert config["training"]["selection_metric"] == "val_auc"
    assert config["collapse_reason"] is None and outcome.collapsed is None
    assert config["score_diagnostics"]["n"] == 20


def test_training_learns_separable_synthetic_task(trained):
    report = trained[1].dev_report
    assert report["roc_auc"] > 0.9, report
    assert sum(map(sum, report["confusion_matrix"])) == 20


def test_trained_model_scores_are_spread(trained):
    """Inference-mode scores of a healthy model must not collapse (dev and unseen audio)."""
    settings, outcome, _ = trained
    assert outcome.dev_report["score_diagnostics"]["spread"] >= MIN_SCORE_SPREAD
    detector = AntiSpoofDetector.load(outcome.model_dir, settings)
    feats, labels = [], []
    for i in range(10):
        for label, audio in ((1, synth_voice(f0=95 + 7 * i, seed=200 + i)),
                             (0, synth_spoof(f0=95 + 7 * i, seed=200 + i))):
            feats.append(antispoof_features(preprocess(audio, SR, settings).signal, SR, settings))
            labels.append(label)
    scores, labels = detector.score_many(feats), np.array(labels)
    assert collapse_problem(score_diagnostics(scores)) is None, score_diagnostics(scores)
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_collapsed_model_is_saved_but_refused(tmp_path):
    """A model whose inference outputs are constant is stored as 'collapsed' and never loads."""
    import keras

    class ConstantOutput(keras.callbacks.Callback):
        def on_train_end(self, logs=None):  # runs after EarlyStopping restores weights
            head = self.model.get_layer("p_bonafide")
            kernel, bias = head.get_weights()
            head.set_weights([np.zeros_like(kernel), np.full_like(bias, -2.0)])

    settings = Settings(antispoof_frames=200)
    features, labels = _features(settings, settings.antispoof_frames)
    idx = np.arange(labels.size)
    outcome = train_model(
        Split(features, labels, idx[:60]), Split(features, labels, idx[60:]), settings,
        tmp_path / "antispoof", "vcollapsed", epochs=1, batch_size=16, seed=1,
        extra_callbacks=[ConstantOutput()],
    )
    assert outcome.collapsed and "collapsed" in outcome.collapsed
    config = json.loads((outcome.model_dir / CONFIG_FILE).read_text())
    assert config["status"] == STATUS_COLLAPSED and config["collapse_reason"] == outcome.collapsed
    with pytest.raises(ModelNotReadyError, match="not marked as trained"):
        AntiSpoofDetector.load(outcome.model_dir, settings)

    # Even if it were registered by mistake, readiness stays fail-closed.
    db = DatabaseManager(tmp_path / "m.db")
    db.initialize()
    db.register_model(MODEL_NAME, "vcollapsed", "antispoof/vcollapsed", metrics={"eval": {"eer": 0.5}})
    manager = ModelManager(db, tmp_path, settings)
    assert not manager.antispoof_status().ready
    with pytest.raises(ModelNotReadyError):
        manager.load_antispoof()


# ---------------------------------------------------------------- inference
def test_load_and_predict(trained):
    settings, outcome, _ = trained
    detector = AntiSpoofDetector.load(outcome.model_dir, settings)
    result = detector.predict(preprocess(synth_voice(f0=133, seed=99), SR, settings).signal, SR, settings)
    assert 0.0 <= result.score <= 1.0
    assert result.passed == (result.score >= settings.antispoof_threshold)
    assert result.label in {"bonafide", "spoof"} and result.model_version == "vtest"


def test_score_many_matches_single(trained):
    settings, outcome, _ = trained
    detector = AntiSpoofDetector.load(outcome.model_dir, settings)
    feats = [antispoof_features(preprocess(a, SR, settings).signal, SR, settings)
             for a in (synth_voice(seed=5), synth_spoof(seed=6), synth_voice(seconds=8, seed=7))]
    batched = detector.score_many(feats)
    single = [detector.score_features(f)[0] for f in feats]
    assert np.allclose(batched, single, atol=1e-5)


def test_feature_settings_mismatch_refused(trained):
    _, outcome, _ = trained
    with pytest.raises(ModelNotReadyError, match="antispoof_frames"):
        AntiSpoofDetector.load(outcome.model_dir, Settings())  # default 400 frames != 200


def test_feature_type_mismatch_refused(trained):
    settings, outcome, _ = trained
    config = json.loads((outcome.model_dir / CONFIG_FILE).read_text())
    assert config["feature_settings"]["antispoof_feature"] == "mfcc"
    with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
        AntiSpoofDetector.load(outcome.model_dir, replace(settings, antispoof_feature="lfcc"))
    # The LFCC filterbank size does not affect an MFCC model.
    AntiSpoofDetector.load(outcome.model_dir, replace(settings, n_lfcc_filters=30))


def test_spectrogram_model_compatibility(tmp_path):
    """Untrained weights suffice: only the recorded feature settings are checked."""
    spec = Settings(antispoof_frames=200, antispoof_feature="spectrogram")
    mfcc = replace(spec, antispoof_feature="mfcc")
    for name, trained_with, rows in (("vspec", spec, 257), ("vmfcc", mfcc, 60)):
        config = {"version": name, "status": "trained", "feature_settings": feature_settings(trained_with),
                  "norm_mean": [0.0] * rows, "norm_std": [1.0] * rows}
        save_model(build_cnn(rows, 200), tmp_path / name, config)
    detector = AntiSpoofDetector.load(tmp_path / "vspec", spec)
    assert detector.model.input_shape == (None, 257, 200, 1)
    # Neither filterbank size matters for the spectrogram; n_fft (the number of bins) does.
    AntiSpoofDetector.load(tmp_path / "vspec", replace(spec, n_lfcc_filters=30, n_mels=60))
    with pytest.raises(ModelNotReadyError, match="n_fft"):
        AntiSpoofDetector.load(tmp_path / "vspec", replace(spec, n_fft=1024))
    for other in ("mfcc", "lfcc"):
        with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
            AntiSpoofDetector.load(tmp_path / "vspec", replace(spec, antispoof_feature=other))
    # And an MFCC model is refused under spectrogram settings.
    with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
        AntiSpoofDetector.load(tmp_path / "vmfcc", spec)
    # Spectrogram features score through the same sliding-window path.
    feats = np.random.default_rng(0).standard_normal((257, 450)).astype(np.float32)
    assert 0.0 <= detector.score_features(feats)[0] <= 1.0


def test_model_without_feature_type_is_mfcc(trained, tmp_path):
    """Models trained before LFCC existed recorded no feature type; they are MFCC models."""
    settings, outcome, _ = trained
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    config = json.loads((outcome.model_dir / CONFIG_FILE).read_text())
    for key in ("antispoof_feature", "n_lfcc_filters"):
        del config["feature_settings"][key]
    (legacy / CONFIG_FILE).write_text(json.dumps(config))
    (legacy / MODEL_FILE).write_bytes((outcome.model_dir / MODEL_FILE).read_bytes())
    AntiSpoofDetector.load(legacy, settings)
    with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
        AntiSpoofDetector.load(legacy, replace(settings, antispoof_feature="lfcc"))


def test_untrained_or_missing_model_refused(trained, tmp_path):
    settings, outcome, _ = trained
    with pytest.raises(ModelNotReadyError, match="not found"):
        AntiSpoofDetector.load(tmp_path, settings)
    broken = tmp_path / "broken"
    broken.mkdir()
    config = json.loads((outcome.model_dir / CONFIG_FILE).read_text())
    (broken / CONFIG_FILE).write_text(json.dumps(config | {"status": "training"}))
    (broken / MODEL_FILE).write_bytes((outcome.model_dir / MODEL_FILE).read_bytes())
    with pytest.raises(ModelNotReadyError, match="not marked as trained"):
        AntiSpoofDetector.load(broken, settings)
    (broken / CONFIG_FILE).write_text("{not json")
    with pytest.raises(ModelNotReadyError, match="corrupt"):
        AntiSpoofDetector.load(broken, settings)


# ------------------------------------------------------------ model manager
def _eval_record(threshold, n=40, eer=0.1):
    return {"n": n, "eer": eer, "threshold": threshold}


def _calibration(threshold, partition="dev", n=40):
    return {"partition": partition, "scoring": "sliding_window_mean", "threshold": threshold, "n": n, "eer": 0.1}


def _assert_antispoof_not_ready(manager, fragment):
    status = manager.antispoof_status()
    assert not status.ready and not status.calibrated and fragment in status.message, status.message
    with pytest.raises(ModelNotReadyError):
        manager.load_antispoof()


def test_model_manager_gating(trained, tmp_path):
    settings, outcome, artifacts = trained
    db = DatabaseManager(tmp_path / "m.db")
    db.initialize()
    manager = ModelManager(db, artifacts, settings)

    _assert_antispoof_not_ready(manager, "Not trained")  # no record

    threshold = settings.antispoof_threshold
    # Training/dev results alone never make it ready.
    db.register_model(MODEL_NAME, "vtest", "antispoof/vtest", metrics={"dev": _eval_record(threshold)})
    _assert_antispoof_not_ready(manager, "NOT calibrated")
    # Dev calibration alone is not an evaluation.
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", _calibration(threshold))
    _assert_antispoof_not_ready(manager, "NOT evaluated")

    # A subset evaluation is not a full evaluation.
    db.update_model_metrics(MODEL_NAME, "vtest", "eval_subset3000", _eval_record(threshold))
    _assert_antispoof_not_ready(manager, "NOT evaluated")

    # Malformed / empty eval records.
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", {"eer": 0.2})
    _assert_antispoof_not_ready(manager, "NOT evaluated")
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", {"n": 40, "eer": 0.2})
    _assert_antispoof_not_ready(manager, "no valid threshold")

    # A completed, acceptable eval is not enough without a valid dev calibration.
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(threshold))
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", {})
    _assert_antispoof_not_ready(manager, "NOT calibrated")
    # Calibration records that do not count: from eval, empty, malformed.
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", _calibration(threshold, partition="eval"))
    _assert_antispoof_not_ready(manager, "NOT calibrated")
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", _calibration(threshold, n=0))
    _assert_antispoof_not_ready(manager, "NOT calibrated")
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", {"partition": "dev", "n": 40})
    _assert_antispoof_not_ready(manager, "not the dev-calibrated threshold")
    # Calibrated at another threshold than the one configured.
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", _calibration(0.3))
    _assert_antispoof_not_ready(manager, "not the dev-calibrated threshold")
    db.update_model_metrics(MODEL_NAME, "vtest", "calibration", _calibration(threshold))

    # Full eval at a different threshold than the one configured.
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(0.3))
    _assert_antispoof_not_ready(manager, "was NOT evaluated")

    # Evaluation completed, but the EER is unacceptable or missing.
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(threshold, eer=0.20))
    _assert_antispoof_not_ready(manager, "exceeds the maximum acceptable 15%")
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(threshold, eer=0.1501))
    _assert_antispoof_not_ready(manager, "exceeds")
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(threshold, eer=float("nan")))
    _assert_antispoof_not_ready(manager, "no valid EER")
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", {"n": 40, "threshold": threshold})
    _assert_antispoof_not_ready(manager, "no valid EER")

    # Valid: dev-calibrated, full eval at that threshold, EER at the limit (inclusive).
    assert MAX_ANTISPOOF_EVAL_EER == 0.15
    db.update_model_metrics(MODEL_NAME, "vtest", "eval", _eval_record(threshold, eer=MAX_ANTISPOOF_EVAL_EER))
    status = manager.antispoof_status()
    assert status.ready and status.calibrated
    assert manager.load_antispoof().version == "vtest"

    # Changing the threshold afterwards makes it NOT READY again.
    changed = ModelManager(db, artifacts, Settings(antispoof_frames=200, antispoof_threshold=0.42))
    _assert_antispoof_not_ready(changed, "not the dev-calibrated threshold")

    # Model validation still applies even with valid records.
    assert ModelManager(db, artifacts, Settings()).antispoof_status().ready is False  # settings mismatch
    db.register_model(MODEL_NAME, "vgone", "antispoof/vgone",
                      metrics={"calibration": _calibration(threshold), "eval": _eval_record(threshold)})
    _assert_antispoof_not_ready(manager, "not found")


def _speaker_record(threshold, trials=30, source="asvspoof2019_la_train_bonafide"):
    """A speaker-verification evaluation record (held-out source by default)."""
    return {"eer": 0.2, "eer_threshold": 0.9, "threshold": threshold, "target_trials": trials,
            "nontarget_trials": 60, "source": source}


def _speaker_calibration(threshold, source="asvspoof2019_la_asv_dev"):
    return {"eer": 0.2, "eer_threshold": threshold, "threshold": threshold, "target_trials": 30,
            "nontarget_trials": 60, "source": source}


def test_speaker_status_fails_closed_until_calibrated_and_evaluated(db, tmp_path, settings):
    manager = ModelManager(db, tmp_path, settings)
    status = manager.speaker_status()
    assert not status.ready and not status.calibrated and "NOT calibrated" in status.message

    # An evaluation at the uncalibrated default threshold never makes it READY.
    db.register_model("speaker_baseline", "v1", "speaker_eval/v1", metrics=_speaker_record(settings.speaker_threshold))
    status = manager.speaker_status()
    assert not status.ready and not status.calibrated and "NOT calibrated" in status.message

    # A calibration at another threshold, or one that used eval data, does not count.
    db.register_model("speaker_threshold", "c1", "speaker_eval/c1", metrics=_speaker_calibration(0.93))
    assert "NOT the calibrated speaker threshold" in manager.speaker_status().message
    db.register_model("speaker_threshold", "c2", "speaker_eval/c2",
                      metrics=_speaker_calibration(settings.speaker_threshold, source="asvspoof2019_la_eval_bonafide"))
    assert "used evaluation data" in manager.speaker_status().message
    db.register_model("speaker_threshold", "c3", "speaker_eval/c3", metrics={"threshold": settings.speaker_threshold})
    assert "NOT calibrated" in manager.speaker_status().message

    # Calibrated at the configured threshold, but the evaluation must be on other data, at that threshold.
    db.register_model("speaker_threshold", "c4", "speaker_eval/c4",
                      metrics=_speaker_calibration(settings.speaker_threshold))
    db.register_model("speaker_baseline", "v2", "speaker_eval/v2",
                      metrics=_speaker_record(settings.speaker_threshold, source="asvspoof2019_la_asv_dev"))
    status = manager.speaker_status()
    assert not status.ready and status.calibrated and "same data" in status.message
    db.register_model("speaker_baseline", "v3", "speaker_eval/v3", metrics=_speaker_record(0.93))
    assert "was NOT evaluated" in manager.speaker_status().message
    db.register_model("speaker_baseline", "v4", "speaker_eval/v4", metrics={"eer": 0.2, "target_trials": 30})
    assert "no valid threshold" in manager.speaker_status().message
    db.register_model("speaker_baseline", "v5", "speaker_eval/v5",
                      metrics={"eer": 0.2, "target_trials": 30, "threshold": settings.speaker_threshold})
    assert "does not say which data" in manager.speaker_status().message
    db.register_model("speaker_baseline", "v6", "speaker_eval/v6",
                      metrics=_speaker_record(settings.speaker_threshold, source="asvspoof2019_la_eval_bonafide"))
    assert "eval partition" in manager.speaker_status().message

    # Valid: calibrated on dev, evaluated at that threshold on held-out speakers.
    db.register_model("speaker_baseline", "v7", "speaker_eval/v7", metrics=_speaker_record(settings.speaker_threshold))
    status = manager.speaker_status()
    assert status.ready and status.calibrated

    # Changing the configured threshold afterwards makes it NOT READY again.
    other = ModelManager(db, tmp_path, Settings(speaker_threshold=settings.speaker_threshold + 0.05))
    assert not other.speaker_status().ready


def test_eval_source_detection():
    from voice_auth.models.model_manager import is_asvspoof_eval_source

    assert is_asvspoof_eval_source("asvspoof2019_la_eval_bonafide")
    assert is_asvspoof_eval_source("asvspoof2019_la_asv_eval")
    assert not is_asvspoof_eval_source("asvspoof2019_la_asv_dev")
    assert not is_asvspoof_eval_source("asvspoof2019_la_train_bonafide")
    assert not is_asvspoof_eval_source("folder:evaluation_volunteers")
