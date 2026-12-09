"""Generate DESPOT1-HIFI reference values from SEPAL.

Writes ``tests/fixtures/sepal/hifi_reference.json`` with

- forward-model signals from ``sepal.t1_fit.spgr_signal`` and
  ``sepal.t1_fit.irspgr_signal``, and
- ``sepal.t1_fit.HIFI`` fits of noisy signals,

for cross-implementation tests of ``osipy.dce.t1_mapping``. SEPAL works in
seconds; the fixture stores times in milliseconds, as osipy does.

SEPAL is not an osipy dependency. To regenerate::

    pip install sepal==1.3.2
    python scripts/generate_hifi_reference.py

References
----------
SEPAL, M. Thrippleton, University of Edinburgh.
https://github.com/mjt320/SEPAL (Apache-2.0).
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sepal.t1_fit import HIFI, irspgr_signal, spgr_signal

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "fixtures"
    / "sepal"
    / "hifi_reference.json"
)

NAN = float("nan")

# Illustrative protocols (not taken from a specific study). Times in ms.
# ``ti = NaN`` marks an SPGR volume.
PROTOCOLS = {
    # 2 IR-SPGR + 3 SPGR, linear ordering, no recovery delay
    "linear": {
        "flip_angles_deg": [5.0, 5.0, 2.0, 5.0, 12.0],
        "tr_ms": [5.4, 5.4, 5.4, 5.4, 5.4],
        "ti_ms": [168.0, 1068.0, NAN, NAN, NAN],
        "n_readout": [160.0, 160.0, NAN, NAN, NAN],
        "delay_ms": [0.0, 0.0, NAN, NAN, NAN],
        "kspace_centre": [0.5, 0.5, NAN, NAN, NAN],
    },
    # 1 IR-SPGR + 3 SPGR, centric ordering, with a recovery delay
    "centric_delay": {
        "flip_angles_deg": [5.0, 3.0, 9.0, 15.0],
        "tr_ms": [5.0, 6.2, 6.2, 6.2],
        "ti_ms": [450.0, NAN, NAN, NAN],
        "n_readout": [64.0, NAN, NAN, NAN],
        "delay_ms": [150.0, NAN, NAN, NAN],
        "kspace_centre": [0.0, NAN, NAN, NAN],
    },
}

T1_MS = [300.0, 800.0, 1400.0, 2500.0, 4000.0]
K_FA = [0.7, 0.9, 1.0, 1.15, 1.3]
M0 = 5000.0
N_FITS = 12
NOISE_SD = 4.0


def _sepal_signal(
    protocol: dict[str, list[float]], t1_ms: float, m0: float, k_fa: float
) -> list[float]:
    signal = []
    for i, fa in enumerate(protocol["flip_angles_deg"]):
        esp = protocol["tr_ms"][i] / 1e3
        ti = protocol["ti_ms"][i]
        if np.isnan(ti):
            value = spgr_signal(m0, t1_ms / 1e3, esp, k_fa * fa)
        else:
            value = irspgr_signal(
                m0,
                t1_ms / 1e3,
                esp,
                ti / 1e3,
                protocol["n_readout"][i],
                k_fa * fa,
                protocol["delay_ms"][i] / 1e3,
                protocol["kspace_centre"][i],
            )
        signal.append(float(value))
    return signal


def _sepal_fitter(protocol: dict[str, list[float]]) -> HIFI:
    return HIFI(
        esp=np.array(protocol["tr_ms"]) / 1e3,
        ti=np.array(protocol["ti_ms"]) / 1e3,
        n=np.array(protocol["n_readout"]),
        b=np.array(protocol["flip_angles_deg"]),
        td=np.array(protocol["delay_ms"]) / 1e3,
        centre=np.array(protocol["kspace_centre"]),
    )


def main() -> None:
    """Generate the fixture."""
    rng = np.random.default_rng(161)
    forward = []
    fits = []
    for name, protocol in PROTOCOLS.items():
        for t1_ms in T1_MS:
            for k_fa in K_FA:
                forward.append(
                    {
                        "protocol": name,
                        "t1_ms": t1_ms,
                        "m0": M0,
                        "k_fa": k_fa,
                        "signal": _sepal_signal(protocol, t1_ms, M0, k_fa),
                    }
                )

        fitter = _sepal_fitter(protocol)
        for _ in range(N_FITS):
            t1_ms = float(rng.uniform(500.0, 3000.0))
            k_fa = float(rng.uniform(0.75, 1.25))
            clean = np.array(_sepal_signal(protocol, t1_ms, M0, k_fa))
            noisy = np.abs(clean + rng.normal(0.0, NOISE_SD, clean.shape))
            s0_fit, t1_fit, k_fa_fit, _ = fitter.proc(noisy)
            fits.append(
                {
                    "protocol": name,
                    "signal": [float(v) for v in noisy],
                    "t1_ms": float(t1_fit) * 1e3,
                    "m0": float(s0_fit),
                    "k_fa": float(k_fa_fit),
                }
            )

    def clean_nan(values: list[float]) -> list[float | None]:
        return [None if np.isnan(v) else v for v in values]

    payload = {
        "source": f"sepal {version('sepal')} (https://github.com/mjt320/SEPAL)",
        "license": "Apache-2.0",
        "units": "times in ms, flip angles in degrees; null marks SPGR volumes",
        "protocols": {
            name: {key: clean_nan(values) for key, values in protocol.items()}
            for name, protocol in PROTOCOLS.items()
        },
        "forward": forward,
        "fits": fits,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"Wrote {OUTPUT} ({len(forward)} forward cases, {len(fits)} fits)")


if __name__ == "__main__":
    main()
