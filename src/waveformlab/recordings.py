"""Signed 8-bit interleaved I,Q with a SigMF metadata sidecar."""

import json

import numpy as np

from .dsp import IQSignal


def encode(x, gain):
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Gain must be positive and finite.")
    values = np.column_stack((x.real, x.imag)) * gain * 128
    clipped = np.mean((values < -128) | (values > 127))
    return np.rint(values).clip(-128, 127).astype(np.int8).tobytes(), float(clipped)


def decode(raw, fs):
    if len(raw) % 2 or not raw:
        raise ValueError("Expected complete I,Q byte pairs.")
    pairs = np.frombuffer(raw, dtype=np.int8).reshape(-1, 2).astype(np.float32)
    return IQSignal((pairs[:, 0] + 1j * pairs[:, 1]) / 128, fs)


def metadata(fs, gain, config):
    return json.dumps(
        {
            "global": {
                "core:version": "1.2.0",
                "core:datatype": "ci8",
                "core:sample_rate": fs,
                "core:description": f"WaveformLab synthetic baseband; normalized gain {gain:g}; "
                f"configuration {config.model_dump_json()}",
            },
            "captures": [{"core:sample_start": 0, "core:frequency": 0}],
            "annotations": [],
        },
        indent=2,
    )
