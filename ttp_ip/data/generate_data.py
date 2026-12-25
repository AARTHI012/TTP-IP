"""
generate_data.py
-----------------
Generates a synthetic, physics-informed run-to-failure dataset for the
turbine bearing subsystem of the TTP-IP platform.

Why synthetic, and why this is defensible in a hackathon:
- Real plant SCADA/CBM histories are not publicly available (proprietary,
  safety-sensitive). The accepted academic substitute is NASA's CMAPSS /
  IMS bearing datasets, but those aren't downloadable in this sandboxed
  environment.
- Instead we simulate multiple "units" (turbine-generator sets) that run
  from a healthy state to failure across many operating cycles, with:
    * a slow, monotonic degradation trend (mechanical wear is cumulative)
    * unit-to-unit variability (manufacturing/assembly variance)
    * sensor noise (measurement uncertainty)
    * operating-condition variability (load, ambient) that mildly modulates
      readings, so the model must learn wear signal from noise, not just
      memorize a clock.
- This produces the same *shape* of learning problem as CMAPSS (predict
  remaining useful life from multivariate sensor trends), which is what
  actually matters for demonstrating the ML approach. Swap this file for
  a real data loader once plant history is available; nothing downstream
  changes (same column contract).
"""

import numpy as np
import pandas as pd
import os

RNG = np.random.default_rng(42)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

N_UNITS = 40
MIN_LIFE, MAX_LIFE = 120, 300  # operating cycles until failure, per unit


def simulate_unit(unit_id: int) -> pd.DataFrame:
    life = RNG.integers(MIN_LIFE, MAX_LIFE)
    cycles = np.arange(1, life + 1)
    frac = cycles / life  # 0 -> healthy, 1 -> failure

    # unit-specific variability (manufacturing tolerance)
    wear_rate = RNG.normal(1.0, 0.12)
    base_vib = RNG.normal(2.0, 0.1)

    # operating condition drift (load/ambient), independent of wear
    load = 90 + RNG.normal(0, 2, size=life) + 3 * np.sin(cycles / 25)
    coal_feed = 42 + RNG.normal(0, 1.2, size=life)

    # degradation signal: non-linear acceleration near failure (realistic
    # bearing wear curves grow faster near end-of-life, not linearly)
    wear_signal = wear_rate * (frac ** 2.2)

    vibration = base_vib + wear_signal * 9 + RNG.normal(0, 0.15, size=life)
    boiler_temp = 540 + 0.4 * wear_signal * 10 + RNG.normal(0, 2.5, size=life)
    steam_pressure = 150 - 0.3 * wear_signal * 8 + RNG.normal(0, 1.0, size=life)
    bearing_temp = 65 + wear_signal * 30 + RNG.normal(0, 1.5, size=life)

    rul = life - cycles  # target: remaining useful life in cycles

    return pd.DataFrame({
        "unit_id": unit_id,
        "cycle": cycles,
        "gen_load_pct": load,
        "coal_feed_tph": coal_feed,
        "turbine_vibration_mms": vibration,
        "boiler_temp_c": boiler_temp,
        "steam_pressure_bar": steam_pressure,
        "bearing_temp_c": bearing_temp,
        "RUL": rul,
    })


def main():
    frames = [simulate_unit(u) for u in range(1, N_UNITS + 1)]
    df = pd.concat(frames, ignore_index=True)
    out_path = os.path.join(OUT_DIR, "turbine_run_to_failure.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows across {N_UNITS} units -> {out_path}")
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
