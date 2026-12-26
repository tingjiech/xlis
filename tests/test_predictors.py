import numpy as np

from xlis.predict import (SPFX, DeviceMean, PerDeviceMF, conformal_quantile, device_margin, pair_features,
                          pair_mask, prediction_metrics, shrunk_group_margin)


def _synthetic(G=3, n=12, seed=0):
    rng = np.random.default_rng(seed)
    a, c = rng.uniform(0, 0.5, (1, n, 1)), rng.uniform(0, 0.5, (1, 1, n))
    u, v = rng.normal(0, 0.3, (n, 2)), rng.normal(0, 0.3, (n, 2))
    Y = np.abs(0.2 + a + c + np.einsum("ir,jr->ij", u, v)[None] * rng.uniform(0.5, 1.5, (G, 1, 1))
               + rng.normal(0, 0.02, (G, n, n)))
    solo = rng.uniform(0.01, 0.2, (n, G))
    feats = pair_features(solo, [f"f{i % 3}" for i in range(n)], [2 ** (i % 4) for i in range(n)])
    return Y, feats


def test_pair_mask_is_symmetric_and_has_expected_density():
    m = pair_mask(np.random.default_rng(0), (3, 40, 40), 0.3)
    assert np.array_equal(m, m.transpose(0, 2, 1))
    assert 0.25 < m.mean() < 0.35


def test_factorization_beats_device_mean():
    Y, feats = _synthetic()
    obs = pair_mask(np.random.default_rng(1), Y.shape, 0.5)
    test = ~obs
    mf = prediction_metrics(Y, PerDeviceMF(seed=0).fit(Y, obs).predict(), test)["mape"]
    mean = prediction_metrics(Y, DeviceMean().fit(Y, obs).predict(), test)["mape"]
    assert mf < mean


def test_spfx_shapes_and_blend_weights():
    Y, feats = _synthetic()
    obs = pair_mask(np.random.default_rng(2), Y.shape, 0.5)
    m = SPFX(seed=0).fit(Y, obs, feats)
    assert m.predict().shape == Y.shape
    assert np.all((m.weights >= 0) & (m.weights <= 1))
    assert np.all(m.upper() >= m.predict())
    assert np.isnan(m.residuals[~obs]).all()


def test_conformal_quantile_order_statistic():
    r = np.arange(1, 20, dtype=float)  # n = 19
    assert conformal_quantile(r, 0.1) == 18.0  # ceil(20 * 0.9) = 18
    assert conformal_quantile(r[:5], 0.1) == np.inf


def test_device_margin_covers_exchangeable_residuals():
    rng = np.random.default_rng(3)
    G, n = 2, 60
    calib = np.abs(rng.normal(0, 1, (G, n, n)))
    obs = pair_mask(rng, (G, n, n), 0.5)
    Q = device_margin(np.where(obs, calib, np.nan), obs, 0.1)
    fresh = np.abs(rng.normal(0, 1, (G, n, n)))
    assert np.mean(fresh <= Q[:, :, None]) >= 0.87


def test_shrinkage_interpolates_between_group_and_device():
    rng = np.random.default_rng(4)
    G, n = 1, 30
    res = rng.normal(0, 1, (G, n, n))
    obs = np.ones((G, n, n), bool)
    groups = np.repeat(np.arange(3), 10)
    tight = shrunk_group_margin(res, obs, groups, 0.1, eta=1e9)
    loose = shrunk_group_margin(res, obs, groups, 0.1, eta=1e-9)
    assert np.allclose(tight, tight[0, 0])  # infinite shrinkage: one pooled value
    assert loose.std() > 0
