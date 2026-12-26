import numpy as np
import pytest

from xlis.interference import compose
from xlis.sched.projection import colocation_gate, project_accelerator, ps_completion_times


class _Req:
    def __init__(self, rid, model, work, deadline):
        self.id, self.model, self.work, self.deadline = rid, model, work, deadline


class _Acc:
    def __init__(self, running=(), queue=()):
        self.type, self.running, self.queue = 0, list(running), list(queue)


class _Sim:
    def __init__(self, solo, K=2):
        self.K, self.now, self.solo = K, 0.0, np.asarray(solo, float)
        self.compat = np.ones((1, len(solo), len(solo)), bool)


def test_ps_completion_matches_step_simulation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        rem = rng.uniform(1, 10, rng.integers(1, 6))
        C, t = 3.0, 0.0
        left, done, now, dt = rem.copy(), np.full(len(rem), np.nan), 0.0, 1e-4
        while np.isnan(done).any():
            active = np.isnan(done)
            left[active] -= C / active.sum() * dt
            now += dt
            done[active & (left <= 0)] = now
        assert np.allclose(ps_completion_times(rem, C, t), done, atol=1e-3)


def test_adding_a_flow_never_speeds_up_others():
    rng = np.random.default_rng(1)
    for _ in range(50):
        rem = rng.uniform(0.1, 5, rng.integers(1, 6))
        before = ps_completion_times(rem, 2.0, 0.0)
        after = ps_completion_times(np.append(rem, rng.uniform(0.1, 5)), 2.0, 0.0)[:-1]
        assert np.all(after >= before - 1e-12)


def test_two_request_projection_matches_closed_form():
    rng = np.random.default_rng(2)
    for _ in range(50):
        S = 1.0 + 2.0 * rng.random((1, 2, 2))
        wr, wc = rng.uniform(0.1, 1.0, 2)
        sim = _Sim([[wr], [wc]])
        acc = _Acc(running=[_Req(1, 0, wr, 10.0)])
        fin = project_accelerator(sim, acc, S, extra=(-1, 1, 10.0))
        s_rc, s_cr = S[0, 0, 1], S[0, 1, 0]
        if wr * s_rc <= wc * s_cr:
            f_r, f_c = wr * s_rc, wr * s_rc + wc - wr * s_rc / s_cr
        else:
            f_c, f_r = wc * s_cr, wc * s_cr + wr - wc * s_cr / s_rc
        assert fin[1] == pytest.approx(f_r)
        assert fin[-1] == pytest.approx(f_c)


def test_adding_a_corunner_never_speeds_up_running_requests():
    rng = np.random.default_rng(3)
    for _ in range(50):
        S = 1.0 + 2.0 * rng.random((1, 3, 3))
        sim = _Sim([[0.5], [0.3], [0.8]], K=3)
        acc = _Acc(running=[_Req(1, 0, rng.uniform(0.1, 0.5), 9.0), _Req(2, 1, rng.uniform(0.1, 0.3), 9.0)])
        before = project_accelerator(sim, acc, S)
        after = project_accelerator(sim, acc, S, extra=(-1, 2, 9.0))
        assert after[1] >= before[1] - 1e-12 and after[2] >= before[2] - 1e-12


def test_gate_prefers_waiting_for_harmful_partner():
    S = np.array([[[1.0, 3.0], [3.0, 1.0]]])  # combined normalized throughput 2/3 < 1
    assert not colocation_gate(S, 0, [(0, 0.2, 0.25)], (1, 0.2, 1.0), 0.0)


def test_gate_accepts_benign_partner():
    S = np.array([[[1.0, 1.1], [1.1, 1.0]]])
    assert colocation_gate(S, 0, [(0, 0.2, 1.0)], (1, 0.2, 1.0), 0.0)


def test_additive_composition():
    S = np.array([[[1.0, 1.5, 2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]])
    assert compose(S, 0, 0, []) == 1.0
    assert compose(S, 0, 0, [1]) == 1.5
    assert compose(S, 0, 0, [1, 2]) == pytest.approx(2.5)
