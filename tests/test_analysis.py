"""Statistics helpers of she_bench.analysis against known values."""
import numpy as np
import pandas as pd
import pytest

from she_bench.analysis import bootstrap_ci, friedman_nemenyi, holm, tost, wilcoxon_vs


def test_holm_matches_hand_computation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]).max() <= 1.0


def test_nemenyi_critical_difference_matches_demsar_table():
    # Demsar (2006), Table 5a: q_0.05 = 2.343 for k = 3; CD = q * sqrt(k (k + 1) / (6 n))
    rng = np.random.default_rng(0)
    M = pd.DataFrame(rng.normal(size=(10, 3)), columns=list("abc"))
    r = friedman_nemenyi(M)
    assert r["cd"] == pytest.approx(2.343 * np.sqrt(3 * 4 / 60), rel=1e-3)


def test_friedman_detects_a_consistently_better_method():
    rng = np.random.default_rng(1)
    M = pd.DataFrame(rng.normal(size=(10, 4)), columns=list("abcd"))
    M["a"] += 5
    r = friedman_nemenyi(M)
    assert r["p"] < 0.01 and r["mean_rank"].index[0] == "a" and r["mean_rank"]["a"] == 1.0
    W = wilcoxon_vs(M, "a")
    assert (W.wins == 10).all() and (W.p_holm < 0.05).all()


def test_tost_and_bootstrap():
    rng = np.random.default_rng(2)
    small = rng.normal(0, 0.005, size=30)
    assert tost(small, 0.05)["p"] < 0.01             # clearly within the margin
    assert tost(small + 0.2, 0.05)["p"] > 0.5        # clearly outside
    lo, hi = bootstrap_ci(np.arange(10.0))
    assert lo < 4.5 < hi
