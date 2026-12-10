"""Integration test: the full pipeline runs end to end on the bundled sample data.

Wraps scripts/smoke_test.py (sample loading -> normalization -> mesh -> C0/C1/C2 rollouts ->
P1/P2 post-processing -> metrics). Skipped if sample_data/ is missing.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sample_data" / "era5_sample.zarr"


def _load_smoke_module():
    spec = importlib.util.spec_from_file_location("smoke_test", ROOT / "scripts" / "smoke_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample_data/ not present (run scripts/make_sample_data.py)")
def test_pipeline_runs_on_sample_data(tmp_path):
    smoke = _load_smoke_module()
    df = smoke.run_smoke(sample_dir=ROOT / "sample_data", out_dir=tmp_path,
                         post_dir=ROOT / "example_outputs" / "post_params", mesh_level=2,
                         hidden_dim=32, processor_layers=1, make_plot=False)

    # persistence + 3 conditions x 3 post-processors, each for 3 variables x 2 leads
    assert len(df) == (1 + 9) * 3 * 2
    assert np.isfinite(df[["rmse", "high_k_retention"]].to_numpy()).all()
    assert (tmp_path / "smoke_metrics.csv").exists()

    # Sanity of the physics: 12 h persistence error is far below climate variability.
    z500 = df[(df.model == "persistence") & (df["var"] == "Z500") & (df.lead_hours == 12)].rmse.item()
    assert 5.0 < z500 < 150.0
