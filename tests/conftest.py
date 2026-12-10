"""Shared pytest fixtures.

Unit tests use small synthetic 64 x 128 grids so they run in seconds on a CPU. WeatherGNN's graph
must match the grid it is fed, so instead of letting each model load the full-size cached mesh
(data/graphs/mesh_L5.pt, built for the 121 x 240 project grid), the tests share one small
level-3 mesh built for 64 x 128 in a temporary folder.
"""

import pytest

from src.graph.build_mesh import build_and_cache_mesh

TEST_LAT, TEST_LON = 64, 128


@pytest.fixture(scope="session")
def small_graph(tmp_path_factory):
    """Path to a level-3 multi-mesh graph built for the 64 x 128 test grid (built once per session)."""
    cache_dir = tmp_path_factory.mktemp("graphs")
    return build_and_cache_mesh(mesh_level=3, n_lat=TEST_LAT, n_lon=TEST_LON, cache_dir=str(cache_dir))
