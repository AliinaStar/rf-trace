"""Stage 6 stub: fill the fingerprint fields from stage 5's answer (P1-5c, #32).

The `cnn1d` backend (P2-7) cuts each detection's window out of the raw IQ and classifies it
(docs/contracts.md, seam 5 -> 6 and 1 -> 6). The stub only lets the chain run end to end: at
`fingerprint.level: model` it repeats the per-track type answer, so `device_pred = type_pred`
and `device_conf = type_conf`. It reads no IQ and has no model, so it computes no `acc_fp`.
"""

from rftrace.config import FingerprintSettings
from rftrace.contracts import TrackResult


def fingerprint(results: list[TrackResult], settings: FingerprintSettings) -> list[TrackResult]:
    """Stage 5 results of one record -> the same results with `device_*` filled."""
    if settings.level != "model":
        # RFUAV has no device id (SerialNumber is a pack number): `device` has nothing to copy.
        raise ValueError(
            f"the stage 6 stub supports fingerprint.level 'model', not {settings.level!r}"
        )
    return [
        TrackResult.model_validate(
            {
                **r.model_dump(),
                "fingerprint_level": "model",
                "device_pred": r.type_pred,
                "device_conf": r.type_conf,
            }
        )
        for r in results
    ]
