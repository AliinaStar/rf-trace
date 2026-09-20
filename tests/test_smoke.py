import importlib

import pytest

STAGES = ["contracts", "io", "spectrogram", "detect", "track", "classify", "fingerprint", "scenes"]


@pytest.mark.parametrize("stage", STAGES)
def test_stage_package_imports(stage):
    importlib.import_module(f"rftrace.{stage}")
