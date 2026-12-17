"""Stage 4B Reliability, Feature Robustness, Calibration & Separation Tests."""

from pathlib import Path

import numpy as np

from backend.services.isl_motion_service import (
    PredictionStabilizer,
    build_features_from_landmark_sequences,
    load_isl_classifier,
    predict_isl_from_features,
)


def test_01_active_v2_model_contract_and_isl_separation():
    bundle = load_isl_classifier(model_version="v2")
    assert bundle is not None
    assert bundle["input_dim"] == 360
    assert bundle["num_classes"] == 262
    assert bundle["feature_set"] == "hands_pose"
    assert "BiLSTM" in bundle["arch"]


def test_02_insufficient_landmark_quality_rejected():
    lh_nan = np.full((20, 21, 3), np.nan, dtype=np.float32)
    rh_nan = np.full((20, 21, 3), np.nan, dtype=np.float32)
    pose_ok = np.full((20, 33, 3), 0.5, dtype=np.float32)
    assert build_features_from_landmark_sequences(lh_nan, rh_nan, pose_ok) is None
    assert build_features_from_landmark_sequences(lh_nan[:3], rh_nan[:3], pose_ok[:3]) is None

    res, probs = predict_isl_from_features(None, confidence_threshold=0.45)
    assert res["status"] == "invalid_input"
    assert res["language"] == "ISL"
    assert res["predicted_sign"] == "UNKNOWN"
    assert res["is_uncertain"] is True
    assert probs is None


def test_03_missing_one_hand_keeps_360d_and_zero_nans():
    rng = np.random.RandomState(7)
    lh_nan = np.full((24, 21, 3), np.nan, dtype=np.float32)
    rh_ok = rng.uniform(0.2, 0.8, (24, 21, 3)).astype(np.float32)
    pose_ok = rng.uniform(0.1, 0.9, (24, 33, 3)).astype(np.float32)
    feats = build_features_from_landmark_sequences(lh_nan, rh_ok, pose_ok)
    assert feats is not None
    arr = feats["hands_pose"]
    assert arr.shape == (64, 360)
    assert int(np.isnan(arr).sum()) == 0
    assert float(arr[:, 136].mean()) == 0.0
    assert float(arr[:, 137].mean()) == 1.0


def test_04_ood_noise_rejected_as_unknown():
    rng = np.random.RandomState(123)
    noise_feats = {"hands_pose": rng.normal(0.0, 1.0, (64, 360)).astype(np.float32)}
    res, probs = predict_isl_from_features(noise_feats, confidence_threshold=0.45)
    assert res["language"] == "ISL"
    assert res["predicted_sign"] == "UNKNOWN"
    assert res["is_uncertain"] is True
    assert probs is not None and probs.shape == (262,)


def test_05_temporal_stabilizer_suppresses_single_frame_flicker():
    stab = PredictionStabilizer(window_size=5, min_streak=2)
    idx_to_label = {str(i): f"sign_{i}" for i in range(262)}
    p_hello = np.zeros(262, dtype=np.float32)
    p_hello[10] = 0.85
    p_flicker = np.zeros(262, dtype=np.float32)
    p_flicker[20] = 0.80

    # Establish sign_10
    stab.update(p_hello, idx_to_label, 0.45)
    s, c, unc = stab.update(p_hello, idx_to_label, 0.45)
    assert s == "sign_10" and not unc
    # Single-frame flicker should not flip stable prediction
    s2, _, _ = stab.update(p_flicker, idx_to_label, 0.45)
    assert s2 == "sign_10"


def test_06_stage4b_experiments_saved_on_d_drive():
    exp_dir = Path(r"D:\ISL_Research_2026\experiments\stage_4B")
    assert (exp_dir / "stage4b_audit_results.json").exists()
    assert (exp_dir / "stage4b_experiments_results.json").exists()
