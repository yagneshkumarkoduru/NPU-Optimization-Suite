"""Tests for the irregular and non-power-of-two workload benchmark.

Covers:
  1. The committed JSON artifact exists and is internally consistent.
  2. Polyhedral traffic-optimal tiles fit the SRAM budget on every workload.
  3. On irregular workloads (non-pow2 GEMM + irregular loop nests) the
     polyhedral traffic-optimal search beats greedy pow2 by at least the
     documented 10% mean target.
  4. The pow2 control workload reproduces the documented 73.29x engine
     reduction (guards against benchmark drift on the square baseline).
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import load_module

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = REPO_ROOT / "results" / "irregular_workloads" / "irregular_workload_benchmark.json"

tiling_module = load_module(
    "implementations/v1_polyhedral_loop_tiling/polyhedral_tiling_engine.py",
    "polyhedral_tiling_engine_irregular",
)
PolyhedralTilingEngine = tiling_module.PolyhedralTilingEngine


@pytest.fixture(scope="module")
def artifact():
    assert ARTIFACT.exists(), f"committed benchmark artifact missing: {ARTIFACT}"
    return json.loads(ARTIFACT.read_text())


def test_artifact_structure_and_consistency(artifact):
    assert artifact["sram_budget_kb"] == 64
    assert "workloads" in artifact and len(artifact["workloads"]) >= 6
    for row in artifact["workloads"]:
        for strategy in ("greedy_pow2", "engine_pow2", "polyhedral_traffic_optimal"):
            entry = row[strategy]
            assert entry["dram_gb"] > 0.0
            assert entry["reduction_x"] > 1.0
            # reduction_x must equal untiled / tiled within rounding
            assert entry["reduction_x"] == pytest.approx(
                row["untiled_gb"] / entry["dram_gb"], rel=1e-2
            )
        # advantage field consistent with the two stored reductions
        expected_adv = (
            row["polyhedral_traffic_optimal"]["reduction_x"]
            / row["greedy_pow2"]["reduction_x"]
            - 1.0
        ) * 100.0
        assert row["polyhedral_advantage_vs_greedy_pct"] == pytest.approx(
            expected_adv, abs=0.05
        )


def test_polyhedral_tiles_fit_sram_budget(artifact):
    engine = PolyhedralTilingEngine(sram_capacity_kb=artifact["sram_budget_kb"])
    for row in artifact["workloads"]:
        Ti, Tj, Tk = row["polyhedral_traffic_optimal"]["tiles"]
        footprint = engine.tile_footprint_bytes(Ti, Tj, Tk)
        assert footprint <= engine.sram_bytes, (
            f"{row['name']}: polyhedral tile {(Ti, Tj, Tk)} footprint "
            f"{footprint} exceeds SRAM budget"
        )
        # footprint recorded in the artifact must match the engine model
        assert row["polyhedral_traffic_optimal"]["footprint_kb"] == pytest.approx(
            footprint / 1024.0, rel=1e-2
        )


def test_irregular_mean_advantage_meets_target(artifact):
    irregular = [
        row for row in artifact["workloads"]
        if row["category"] in ("non-pow2-gemm", "irregular-loop-nest")
    ]
    assert len(irregular) >= 4
    mean_adv = sum(r["polyhedral_advantage_vs_greedy_pct"] for r in irregular) / len(irregular)
    assert mean_adv == pytest.approx(artifact["irregular_mean_advantage_pct"], abs=0.01)
    assert mean_adv >= 10.0, (
        f"polyhedral traffic-optimal search must beat greedy pow2 by >=10% "
        f"on irregular workloads, got {mean_adv:+.2f}%"
    )
    assert artifact["irregular_target_met"] is True


def test_pow2_control_matches_documented_engine_reduction(artifact):
    control = next(
        row for row in artifact["workloads"] if row["category"] == "pow2-control"
    )
    # The shipped engine's documented 73.29x on 1024^3 must be reproduced
    assert control["engine_pow2"]["reduction_x"] == pytest.approx(73.29, abs=0.01)
