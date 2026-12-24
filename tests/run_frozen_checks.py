"""Discover the suite with explicit exclusions for the read-only frozen handoff."""
import unittest

# Class fixtures run even if individual test methods are skipped. These classes
# train synthetic models in setup, invoke training CLIs, or create calibrators.
FIT_FIXTURES = {
    "ConstantTests", "RunBaselinesTests", "RunBoostedTests", "AbsoluteObjectiveTests",
    "ArtifactTests", "FreezeTests", "SigmoidTests", "NativeShapTests", "InferenceTests",
    "ReproductionSmokeTest", "HoldoutTests", "DashboardTests", "ReportingTests",
}
FIT_METHODS = (
    "test_train_freeze_score", "test_boosted_run_labels", "test_set_b_run_matches_set_a",
)


def read_only(suite):
    """Filter before unittest can invoke any excluded class fixture."""
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from read_only(test)
        elif type(test).__name__ not in FIT_FIXTURES and not test.id().split(".")[-1].startswith(FIT_METHODS):
            yield test


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover("tests")
    checks = unittest.TestSuite(list(read_only(suite)))
    print(f"{checks.countTestCases()} selected from {suite.countTestCases()} discovered", flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(checks)
    raise SystemExit(not result.wasSuccessful())
