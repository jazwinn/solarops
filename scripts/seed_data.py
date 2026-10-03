"""Generate realistic PV string telemetry.

Telemetry is simulated from first-principles module physics (single-diode-like
irradiance/temperature scaling of Isc and Voc, NOCT cell-temperature model,
linear ageing) and then perturbed by fault-specific electrical/thermal signatures:

* Normal               healthy string, sensor noise only
* Partial_Shading      bypass diodes activate -> Vmp drops, Voc ~unchanged, low Vmp/Voc
* Line_to_Line_Fault   modules shorted out of the string -> Voc and Vmp drop together
* Open_Circuit         string delivers ~0 A; voltage sits at Voc or the MPPT bus
* Hotspot_Degradation  cell-level heating -> elevated module temperature, Imp loss

Usage:
    python -m scripts.seed_data [--rows 5000] [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.logging_utils import get_logger  # noqa: E402
from core.settings import get_settings  # noqa: E402
from scripts.reference_docs import REFERENCE_DOCS  # noqa: E402

logger = get_logger(__name__)

FAULT_CLASSES: tuple[str, ...] = (
    "Normal",
    "Partial_Shading",
    "Line_to_Line_Fault",
    "Open_Circuit",
    "Hotspot_Degradation",
)

# Realistic (not perfectly balanced) class mix: healthy strings dominate.
CLASS_WEIGHTS: dict[str, float] = {
    "Normal": 0.40,
    "Partial_Shading": 0.18,
    "Line_to_Line_Fault": 0.13,
    "Open_Circuit": 0.13,
    "Hotspot_Degradation": 0.16,
}

# Inverter model -> modules per string (see inverter manual Sec 2).
INVERTER_MODELS: dict[str, int] = {
    "SUN2000-100KTL-M1": 22,
    "SUN2000-215KTL-H3": 28,
    "SUN2000-330KTL-H1": 30,
}


@dataclass(frozen=True)
class ModuleSpec:
    """~550 W mono-PERC 144-half-cell module datasheet values at STC."""

    voc_stc: float = 49.6
    vmp_stc: float = 41.7
    isc_stc: float = 13.95
    imp_stc: float = 13.20
    alpha_isc: float = 0.00048  # 1/C
    beta_voc: float = -0.0027  # 1/C
    noct: float = 45.0  # C
    n_cells: int = 72  # series cell-equivalents per module
    ideality: float = 1.2
    thermal_voltage: float = 0.0257  # kT/q at ~25 C


MODULE = ModuleSpec()


def _build_fleet(rng: np.random.Generator, n_inverters: int = 12, strings_per_inv: int = 20) -> pd.DataFrame:
    """Static string inventory: id, inverter model, modules/string, panel age."""
    models = list(INVERTER_MODELS)
    rows = []
    for inv in range(1, n_inverters + 1):
        model = models[(inv - 1) % len(models)]
        # Each inverter block was commissioned in one phase -> shared base age.
        block_age = rng.uniform(0.5, 14.0)
        for s in range(1, strings_per_inv + 1):
            rows.append(
                {
                    "string_id": f"INV{inv:02d}-S{s:02d}",
                    "inverter_model": model,
                    "n_modules": INVERTER_MODELS[model],
                    "panel_age_years": round(float(np.clip(block_age + rng.normal(0, 0.3), 0.1, 15.0)), 1),
                }
            )
    return pd.DataFrame(rows)


def _healthy_operating_point(
    rng: np.random.Generator,
    n: int,
    n_modules: np.ndarray,
    age: np.ndarray,
    irradiance: np.ndarray,
    ambient: np.ndarray,
) -> dict[str, np.ndarray]:
    """Physics model of a healthy string's MPP and I-V endpoints."""
    m = MODULE
    wind_factor = rng.uniform(0.80, 1.15, n)
    # Back-of-module RTD placement varies -> ~2 C sensor scatter.
    module_temp = ambient + (m.noct - 20.0) / 800.0 * irradiance * wind_factor + rng.normal(0, 2.0, n)

    g_ratio = np.clip(irradiance / 1000.0, 1e-3, None)
    dt = module_temp - 25.0

    isc_mod = m.isc_stc * g_ratio * (1 + m.alpha_isc * dt)
    voc_mod = (
        m.voc_stc * (1 + m.beta_voc * dt)
        + m.n_cells * m.ideality * m.thermal_voltage * np.log(g_ratio)
    )
    # Fill-factor ratios drift slightly with irradiance.
    vmp_ratio = (m.vmp_stc / m.voc_stc) - 0.01 * (1 - g_ratio) + rng.normal(0, 0.004, n)
    imp_ratio = (m.imp_stc / m.isc_stc) + rng.normal(0, 0.004, n)

    # Ageing: ~0.5 %/yr power loss, mostly current (LID/LeTID), plus 0-6 % soiling.
    degradation = (1 - rng.normal(0.0050, 0.0008, n) * age) * (1 - rng.uniform(0.0, 0.06, n))

    return {
        "module_temp_c": module_temp,
        "i_sc_a": isc_mod * (1 - 0.6 * (1 - degradation)),
        "i_mp_a": isc_mod * imp_ratio * degradation,
        "v_oc_v": voc_mod * n_modules,
        "v_mp_v": voc_mod * vmp_ratio * n_modules * (1 - 0.3 * (1 - degradation)),
    }


def _sample_irradiance(rng: np.random.Generator, n: int, low_sun_bias: bool = False) -> np.ndarray:
    """Plane-of-array irradiance (W/m2). Shading events skew to low sun angles."""
    a, b = (1.5, 2.4) if low_sun_bias else (2.2, 1.6)
    return 150.0 + 950.0 * rng.beta(a, b, n)


def generate_telemetry(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate the labelled telemetry dataframe."""
    rng = np.random.default_rng(seed)
    fleet = _build_fleet(rng)

    counts = {c: int(round(w * n_rows)) for c, w in CLASS_WEIGHTS.items()}
    counts["Normal"] += n_rows - sum(counts.values())  # absorb rounding

    frames: list[pd.DataFrame] = []
    for label, n in counts.items():
        # Hotspots concentrate on older strings; other faults are age-agnostic.
        if label == "Hotspot_Degradation":
            w = fleet["panel_age_years"].to_numpy() ** 1.5
            w = w / w.sum()
        else:
            w = None
        strings = fleet.iloc[rng.choice(len(fleet), size=n, p=w)].reset_index(drop=True)

        irradiance = _sample_irradiance(rng, n, low_sun_bias=(label == "Partial_Shading"))
        ambient = rng.uniform(8.0, 40.0, n)
        n_mod = strings["n_modules"].to_numpy(dtype=float)
        age = strings["panel_age_years"].to_numpy(dtype=float)

        op = _healthy_operating_point(rng, n, n_mod, age, irradiance, ambient)
        # 0 = incipient, 1 = severe. Skewed mild: most field faults are caught early,
        # and incipient ones genuinely overlap healthy strings.
        severity = rng.beta(1.3, 2.2, n)

        if label == "Partial_Shading":
            bypassed_frac = (0.02 + 0.30 * severity) * rng.uniform(0.9, 1.0, n)
            op["v_mp_v"] *= 1 - bypassed_frac
            op["i_mp_a"] *= 1 - rng.uniform(0.02, 0.15, n)
            op["v_oc_v"] *= 1 - rng.uniform(0.0, 0.02, n)
            op["i_sc_a"] *= rng.uniform(0.95, 1.0, n)
            op["module_temp_c"] -= rng.uniform(0.0, 3.0, n)

        elif label == "Line_to_Line_Fault":
            shorted_frac = 0.04 + 0.45 * severity  # ~1 module of 22 at the mild end
            op["v_oc_v"] *= 1 - shorted_frac
            op["v_mp_v"] *= (1 - shorted_frac) * rng.uniform(0.97, 1.02, n)
            op["i_mp_a"] *= rng.uniform(0.85, 1.25, n)  # backfeed/mismatch from parallel strings
            op["i_sc_a"] *= rng.uniform(1.0, 1.06, n)
            op["module_temp_c"] += rng.uniform(0.0, 3.0, n)

        elif label == "Open_Circuit":
            # Half of the cases: break at combiner -> string floats at Voc.
            # Other half: inverter-side sensor reads the shared MPPT bus voltage.
            at_voc = rng.random(n) < 0.5
            op["v_mp_v"] = np.where(at_voc, op["v_oc_v"] * rng.uniform(0.97, 1.0, n), op["v_mp_v"])
            op["i_mp_a"] = np.abs(rng.normal(0.0, 0.08, n))
            op["i_sc_a"] = np.abs(rng.normal(0.0, 0.12, n))
            op["module_temp_c"] += rng.uniform(1.0, 4.0, n)  # no power extracted -> hotter

        elif label == "Hotspot_Degradation":
            g_scale = np.clip(irradiance / 1000.0, 0.2, 1.1)
            op["module_temp_c"] += (3.0 + 25.0 * severity) * g_scale
            op["i_mp_a"] *= 1 - (0.02 + 0.20 * severity)
            op["v_mp_v"] *= rng.uniform(0.95, 1.0, n)
            op["i_sc_a"] *= rng.uniform(0.97, 1.0, n)

        # Instrument noise (class 0.5 voltage, class 1 current transducers).
        op["v_mp_v"] *= 1 + rng.normal(0, 0.005, n)
        op["v_oc_v"] *= 1 + rng.normal(0, 0.005, n)
        op["i_mp_a"] = np.clip(op["i_mp_a"] * (1 + rng.normal(0, 0.01, n)), 0.0, None)
        op["i_sc_a"] = np.clip(op["i_sc_a"] * (1 + rng.normal(0, 0.01, n)), 0.0, None)

        # The plant pyranometer is not co-located with every string: the *reported*
        # irradiance carries ~4 % error relative to what the string actually sees.
        irradiance_measured = irradiance * (1 + rng.normal(0, 0.04, n))

        frames.append(
            pd.DataFrame(
                {
                    "string_id": strings["string_id"],
                    "inverter_model": strings["inverter_model"],
                    "irradiance_wm2": irradiance_measured.round(1),
                    "ambient_temp_c": ambient.round(1),
                    "module_temp_c": op["module_temp_c"].round(1),
                    "v_mp_v": op["v_mp_v"].round(1),
                    "i_mp_a": op["i_mp_a"].round(2),
                    "v_oc_v": op["v_oc_v"].round(1),
                    "i_sc_a": op["i_sc_a"].round(2),
                    "panel_age_years": age,
                    "fault_label": label,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_reference_docs(docs_dir: Path) -> list[Path]:
    """Write the three illustrative Markdown fixtures (used by the offline tests)."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, content in REFERENCE_DOCS.items():
        path = docs_dir / filename
        path.write_text(content.lstrip(), encoding="utf-8")
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    seed = args.seed if args.seed is not None else settings.random_seed

    df = generate_telemetry(args.rows, seed)
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.telemetry_csv, index=False)
    logger.info(
        "telemetry_written",
        extra={"path": str(settings.telemetry_csv), "rows": len(df), "class_counts": df["fault_label"].value_counts().to_dict()},
    )
    # The knowledge base is the official LONGi / Huawei PDFs (python -m scripts.fetch_docs).
    # write_reference_docs() remains for tests, which use the illustrative fixtures offline.


if __name__ == "__main__":
    main()
