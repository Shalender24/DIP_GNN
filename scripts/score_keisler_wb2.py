"""Score Keisler (2022) forecasts from WeatherBench 2 with this project's own metrics.

Keisler's 2020 forecasts are public on the same 1.5-degree grid as our test set. They are
scored here against our ERA5 truth with the functions in src/evaluate.py, on every
STRIDE-th start time (7.5 days apart, so 00 and 12 UTC are both covered). Our own models are
scored on the same start times so the comparison is like for like.

Run from the repository root (needs xarray, zarr, gcsfs):
    python scripts/score_keisler_wb2.py
Output: results/metrics/keisler_wb2.csv
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.getcwd())
from src.evaluate import compute_acc_per_init, compute_lat_weighted_rmse_per_init  # noqa: E402

URL = "gs://weatherbench2/datasets/keisler/2020-240x121_equiangular_with_poles_conservative.zarr"
LEADS = [6, 12, 24, 72, 120]
STRIDE = 15
FIELDS = {  # name: (WB2 variable, level, factor to our units)
    "Z500": ("geopotential", 500, 1 / 9.80665),
    "T850": ("temperature", 850, 1.0),
    "Q700": ("specific_humidity", 700, 1000.0),
}
OURS = {f"C{c}_P{p}": f"C{c}_seed0_test" + (f"_P{p}" if p else "") for c in (0, 1, 2) for p in (0, 1, 2)}
OURS["persistence"] = "persistence_test"


def local(name):
    """Open one of our forecast stores (results/forecasts/<name>.zarr) at the compared leads."""
    ds = xr.open_zarr(f"results/forecasts/{name}.zarr", chunks=None)
    return ds["forecast"].sel(lead_hours=LEADS)


def main():
    """Score Keisler and all nine of our C x P combinations on the same start times.

    Optional argv[1]: folder for cached Keisler downloads (default ./keisler_cache), so that
    re-runs do not download from Google Cloud Storage again.
    """
    cache = sys.argv[1] if len(sys.argv) > 1 else "keisler_cache"
    os.makedirs(cache, exist_ok=True)

    truth, clim = local("truth_test"), local("climatology_test")
    inits = truth.init_time.values[::STRIDE]
    names = [str(v) for v in truth["var"].values]
    lats = truth.latitude.values

    remote = xr.open_zarr(URL, storage_options={"token": "anon"}, chunks=None)
    assert np.allclose(remote.latitude, lats) and np.allclose(remote.longitude, truth.longitude)

    def fetch(i):
        """Download (or load from cache) Keisler fields for start time i: (lead, var, lat, lon)."""
        path = f"{cache}/{i}.npy"
        if os.path.exists(path):
            return np.load(path)
        out = []
        for n in names:
            var, level, factor = FIELDS[n]
            x = remote[var].sel(time=inits[i], level=level, prediction_timedelta=LEADS)
            out.append(x.transpose("prediction_timedelta", "latitude", "longitude").values * factor)
        a = np.stack(out, axis=1).astype("float32")  # lead, var, lat, lon
        np.save(path, a)
        return a

    with ThreadPoolExecutor(6) as pool:
        keisler = np.stack(list(pool.map(fetch, range(len(inits)))))
    print("Keisler", keisler.shape, "missing values:", int(np.isnan(keisler).sum()), flush=True)

    # Drop start times with missing Keisler data for every model (the ACC code would score them as 0)
    ok = ~np.isnan(keisler).any(axis=(1, 2, 3, 4))
    print("dropped:", inits[~ok], "kept:", int(ok.sum()))
    keisler, inits = keisler[ok], inits[ok]
    idx = np.arange(0, truth.sizes["init_time"], STRIDE)[ok]
    t, c = truth.isel(init_time=idx).values, clim.isel(init_time=idx).values
    ref = pd.read_csv("results/metrics/metrics_long.csv").set_index(["combo", "var", "lead_hours"])

    rows = []
    for model in ["Keisler", *OURS]:
        f = keisler if model == "Keisler" else local(OURS[model]).isel(init_time=idx).values
        for l, lead in enumerate(LEADS):
            for v, n in enumerate(names):
                a = f[:, l, v], t[:, l, v]
                row = dict(model=model, var=n, lead_hours=lead, n=len(inits),
                           rmse=compute_lat_weighted_rmse_per_init(*a, lats).mean(),
                           acc=compute_acc_per_init(*a, c[:, l, v], lats).mean())
                if model != "Keisler":  # all-721 values, to check that this script agrees
                    row["rmse_721"] = ref.loc[(model, n, lead), "rmse"]
                    row["acc_721"] = ref.loc[(model, n, lead), "acc"]
                rows.append(row)
        del f

    # Exact check: C0+P0 on all 721 start times must reproduce metrics_long.csv
    full, tfull = local("C0_seed0_test").values, truth.values
    for l, lead in enumerate(LEADS):
        for v, n in enumerate(names):
            got = compute_lat_weighted_rmse_per_init(full[:, l, v], tfull[:, l, v], lats).mean()
            want = ref.loc[("C0_P0", n, lead), "rmse"]
            assert abs(got / want - 1) < 1e-3, (n, lead, got, want)
    print("check passed: C0+P0 reproduces metrics_long.csv")

    df = pd.DataFrame(rows)
    df.to_csv("results/metrics/keisler_wb2.csv", index=False)
    for m in ("rmse", "acc"):
        print(m); print(df.pivot_table(index=["var", "lead_hours"], columns="model", values=m).round(4).to_string())
    sys.stdout.flush()
    os._exit(0)  # gcsfs can hang at interpreter exit on Windows


if __name__ == "__main__":
    main()
