import numpy as np

from decision_engine import (
    DecisionEngine,
    DecisionOutcome,
    RiskLevel,
    get_decision_engine,
)


def assert_equal(actual, expected, message):
    if actual != expected:
        raise AssertionError(f"{message} | expected={expected}, actual={actual}")


def assert_close(actual, expected, tol=1e-6, message="Values differ"):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{message} | expected={expected}, actual={actual}")


def test_entropy_and_margin():
    engine = DecisionEngine()

    probs = np.array([0.7, 0.2, 0.1, 0.0, 0.0])
    entropy = engine.compute_entropy(probs)
    margin = engine.compute_margin(probs)

    assert entropy > 0
    assert_close(margin, 0.5, message="Margin computation failed")


def test_auto_accept():
    engine = DecisionEngine(
        high_confidence_threshold=0.85,
        low_confidence_threshold=0.60,
        entropy_threshold=1.0,
    )

    probs = np.array([0.92, 0.03, 0.02, 0.02, 0.01])
    result = engine.process(probs, contract_id="contract-auto")

    assert_equal(result.predicted_class, 0, "Predicted class mismatch")
    assert_equal(result.decision_outcome, DecisionOutcome.AUTO_ACCEPT.value, "Should auto-accept")
    assert_equal(result.active_learning_triggered, False, "AL should not trigger")
    assert_equal(result.risk_level, RiskLevel.CRITICAL.value, "Risk level mismatch for delegatecall")


def test_manual_review_medium_confidence():
    engine = DecisionEngine(
        high_confidence_threshold=0.85,
        low_confidence_threshold=0.60,
        entropy_threshold=1.0,
    )

    # Confidence is 0.40 < low_confidence_threshold (0.60) → AL trigger (correct behaviour)
    probs = np.array([0.40, 0.30, 0.15, 0.10, 0.05])
    result = engine.process(probs, contract_id="contract-review")

    assert_equal(
        result.decision_outcome,
        DecisionOutcome.ACTIVE_LEARNING_TRIGGER.value,
        "Should trigger active learning because confidence is below low threshold",
    )
    assert_equal(result.active_learning_triggered, True, "AL should trigger for low confidence")


def test_active_learning_low_confidence():
    engine = DecisionEngine(
        high_confidence_threshold=0.85,
        low_confidence_threshold=0.60,
        entropy_threshold=1.0,
    )

    probs = np.array([0.25, 0.25, 0.20, 0.15, 0.15])
    result = engine.process(probs, contract_id="contract-al")

    assert_equal(result.decision_outcome, DecisionOutcome.ACTIVE_LEARNING_TRIGGER.value, "Should trigger active learning")
    assert_equal(result.active_learning_triggered, True, "AL flag should be true")


def test_batch_process_and_candidates():
    engine = DecisionEngine(
        high_confidence_threshold=0.85,
        low_confidence_threshold=0.60,
        entropy_threshold=1.0,
    )

    batch = np.array([
        [0.92, 0.03, 0.02, 0.02, 0.01],  # auto accept   (conf=0.92)
        [0.40, 0.30, 0.15, 0.10, 0.05],  # active learning (conf=0.40 < 0.60)
        [0.25, 0.25, 0.20, 0.15, 0.15],  # active learning (conf=0.25 < 0.60)
    ])
    results = engine.batch_process(batch, contract_ids=["a", "b", "c"])
    candidates = engine.get_active_learning_candidates(results)

    assert_equal(len(results), 3, "Batch size mismatch")
    assert_equal(candidates, [1, 2], "Active learning candidate detection failed")


def test_threshold_update():
    engine = DecisionEngine()

    engine.update_thresholds(high_confidence=0.90, low_confidence=0.50, entropy=0.80)

    assert_close(engine.high_confidence_threshold, 0.90, message="High threshold update failed")
    assert_close(engine.low_confidence_threshold, 0.50, message="Low threshold update failed")
    assert_close(engine.entropy_threshold, 0.80, message="Entropy threshold update failed")


def test_class_name_normalization():
    custom_names = {
        "0": "./Dataset/reentrancy (RE)/",
        "1": "integer overflow",
        "2": "timestamp dependency (old)",
        "3": "safe/",
        "4": "dangerous delegatecall",
    }

    engine = DecisionEngine(class_names=custom_names)

    assert_equal(engine.CLASS_NAMES[0], "Reentrancy", "Normalization failed for class 0")
    assert_equal(engine.CLASS_NAMES[1], "Integer Overflow", "Normalization failed for class 1")
    assert_equal(engine.CLASS_NAMES[2], "Timestamp Dependency", "Normalization failed for class 2")
    assert_equal(engine.CLASS_NAMES[3], "Safe", "Normalization failed for class 3")
    assert_equal(engine.CLASS_NAMES[4], "Dangerous Delegatecall", "Normalization failed for class 4")


def test_singleton_reuse():
    engine1 = get_decision_engine()
    engine2 = get_decision_engine()

    assert_equal(engine1 is engine2, True, "Singleton instance not reused")


def run_all_tests():
    tests = [
        test_entropy_and_margin,
        test_auto_accept,
        test_manual_review_medium_confidence,
        test_active_learning_low_confidence,
        test_batch_process_and_candidates,
        test_threshold_update,
        test_class_name_normalization,
        test_singleton_reuse,
    ]

    passed = 0
    for test in tests:
        try:
            test()
            print(f"[PASS] {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")

    print(f"\n{passed}/{len(tests)} tests passed.")

    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    run_all_tests()
