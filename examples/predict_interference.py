"""Predict co-location slowdowns from sparse profiles and build the envelopes used by XLIS.

Requires the measurement data: ``xlis download``.
"""
import numpy as np

from xlis.paper import load_data
from xlis.predict import (SPFX, FeatureGBT, PerDeviceMF, device_margin, pair_mask, prediction_metrics,
                          shrunk_group_margin, coverage_report)

data = load_data()  # Gavel co-location measurements: 26 DNN workloads on K80, P100 and V100
rng = np.random.default_rng(0)
observed = data.valid & pair_mask(rng, data.Y.shape, 0.3)  # profile 30% of the pairs on each GPU type
test = data.valid & ~observed

for model in [PerDeviceMF(seed=0), FeatureGBT(), SPFX(seed=0)]:
    P = model.fit(data.Y, observed, data.features).predict()
    m = prediction_metrics(data.Y, P, test)
    print(f"{model.name:14s} MAPE {m['mape']:5.1f}%   Spearman {m['spear']:.2f}")

spfx = SPFX(seed=0).fit(data.Y, observed, data.features)
groups = np.array([sorted(set(data.gavel.families)).index(f) for f in data.gavel.families])
for name, Q in [("device-level", device_margin(spfx.residuals, observed, 0.1)),
                ("shrunk group", shrunk_group_margin(spfx.residuals, observed, groups, 0.1))]:
    r = coverage_report(data.Y, spfx.predict(), Q, test, groups)
    print(f"{name:14s} coverage {100 * r['cov']:.1f}% (target 90%)  mean width {r['width']:.2f}")
