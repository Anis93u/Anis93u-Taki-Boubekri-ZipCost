"""
DataPipeline.py - Phase 3 inference layer.

predict_monthly_expenses(zip_code, sqft, occupants) -> dict

Flow:
  1. Sanitize + validate ZIP (strip, 5 digits, exists in HUD crosswalk)
  2. Try ML pipeline (model_pipeline.joblib)
  3. On any failure / unmapped ZIP -> county baseline fallback
     (groceries scaled by household size via food_scaling_baselines.json)
"""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

# ----------------------------------------------------------------------
# CONFIG - adjust these to match the real files/columns
# ----------------------------------------------------------------------
DATA_DIR = Path("data")
MODEL_PATH = Path("model_pipeline.joblib")
CROSSWALK_PATH = DATA_DIR / "Geo_HUD_ZIP_Crosswalk_3Counties.parquet"
MASTER_PATH = DATA_DIR / "master_living_costs_clustered.parquet"
COUNTY_BASELINES_PATH = Path("county_baselines.json")
FOOD_SCALING_PATH = Path("food_scaling_baselines.json")

ZIP_COL = "zip"                  # ZIP column in crosswalk + master
COUNTY_COL = "county"            # county column in crosswalk
TWIA_COL = "twia_mandatory"      # 0/1 flag
TARGETS = ["electric", "water", "insurance", "groceries"]  # model output order
DEFAULT_COUNTY = None            # set to a county name to use if county unknown

# Assumed JSON schemas:
# county_baselines.json:      {"Harris": {"electric": 140.0, "water": 60.0,
#                                         "insurance": 120.0, "groceries": 400.0}, ...}
#   (groceries = baseline for a 1-person household unless noted below)
# food_scaling_baselines.json: {"1": 1.0, "2": 1.8, ..., "8": 5.6}
#   multiplier on 1-person grocery cost, keyed by household size 1-8
# ----------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_assets():
    """Load everything once; later calls are cached (keeps latency low)."""
    assets = {"model": None, "crosswalk": None, "features": None,
              "county_baselines": {}, "food_scaling": {}}

    assets["county_baselines"] = json.loads(COUNTY_BASELINES_PATH.read_text())
    assets["food_scaling"] = json.loads(FOOD_SCALING_PATH.read_text())

    cw = pd.read_parquet(CROSSWALK_PATH)
    cw[ZIP_COL] = cw[ZIP_COL].astype(str).str.zfill(5)
    assets["crosswalk"] = cw.drop_duplicates(ZIP_COL).set_index(ZIP_COL)

    try:
        assets["model"] = joblib.load(MODEL_PATH)
        master = pd.read_parquet(MASTER_PATH)
        master[ZIP_COL] = master[ZIP_COL].astype(str).str.zfill(5)
        assets["features"] = master.drop_duplicates(ZIP_COL).set_index(ZIP_COL)
    except FileNotFoundError:
        # Model not delivered yet -> fallback-only mode
        assets["model"] = None
    return assets


def _clean_zip(zip_code):
    z = str(zip_code).strip()
    return z if re.fullmatch(r"\d{5}", z) else None


def _grocery_multiplier(occupants, scaling):
    key = str(int(occupants))
    if key in scaling:
        return float(scaling[key])
    return float(occupants)  # last-resort linear scaling


def _fallback(county, occupants, assets, reason, zip_clean=None, twia=0):
    base = assets["county_baselines"].get(county) or (
        assets["county_baselines"].get(DEFAULT_COUNTY) if DEFAULT_COUNTY else None)
    if base is None:
        # Median across all counties as final safety net
        df = pd.DataFrame(assets["county_baselines"]).T
        base = df[TARGETS].median().to_dict()
        reason += "; unknown county -> all-county median"
    out = {t: float(base[t]) for t in TARGETS}
    out["groceries"] *= _grocery_multiplier(occupants, assets["food_scaling"])
    return _package(out, county, zip_clean, twia, used_fallback=True, reason=reason)


def _package(costs, county, zip_clean, twia, used_fallback, reason=None):
    costs = {k: round(v, 2) for k, v in costs.items()}
    costs["total"] = round(sum(costs[t] for t in TARGETS), 2)
    costs.update({"zip": zip_clean, "county": county,
                  "twia_mandatory": int(twia),
                  "used_fallback": used_fallback,
                  "fallback_reason": reason})
    return costs


def predict_monthly_expenses(zip_code, sqft, occupants):
    """Return predicted monthly costs. Never raises on bad user input."""
    assets = _load_assets()
    try:
        occupants = max(1, min(8, int(occupants)))
        sqft = float(sqft)
    except (TypeError, ValueError):
        occupants, sqft = 1, 1500.0

    z = _clean_zip(zip_code)
    if z is None:
        return _fallback(DEFAULT_COUNTY, occupants, assets, "invalid ZIP format")
    if z not in assets["crosswalk"].index:
        return _fallback(DEFAULT_COUNTY, occupants, assets, "ZIP not in HUD crosswalk", z)

    row = assets["crosswalk"].loc[z]
    county = row.get(COUNTY_COL)
    twia = row.get(TWIA_COL, 0) if TWIA_COL in row.index else 0

    model, feats = assets["model"], assets["features"]
    if model is None or feats is None or z not in feats.index:
        return _fallback(county, occupants, assets,
                         "model unavailable" if model is None else "ZIP missing from features",
                         z, twia)
    try:
        X = feats.loc[[z]].copy()
        X["sqft"], X["occupants"] = sqft, occupants
        cols = getattr(model, "feature_names_in_", None)
        if cols is not None:
            X = X.reindex(columns=list(cols))
        pred = model.predict(X)[0]
        costs = dict(zip(TARGETS, map(float, pred)))
        return _package(costs, county, z, twia, used_fallback=False)
    except Exception as e:  # any model/feature error -> safe fallback
        return _fallback(county, occupants, assets, f"model error: {e}", z, twia)


def benchmark(zip_code="77002", sqft=1800, occupants=3, n=200):
    """Latency check: target < 150 ms per request (inference only; add UI time separately)."""
    predict_monthly_expenses(zip_code, sqft, occupants)  # warm cache
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        predict_monthly_expenses(zip_code, sqft, occupants)
        times.append((time.perf_counter() - t0) * 1000)
    s = pd.Series(times)
    print(f"mean {s.mean():.2f} ms | p95 {s.quantile(.95):.2f} ms | max {s.max():.2f} ms")
    return s


if __name__ == "__main__":
    print(predict_monthly_expenses(" 77002 ", 1800, 3))
    print(predict_monthly_expenses("00000", 1800, 3))  # fallback path
    benchmark()
