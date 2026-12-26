"""Writing a new scheduler.

A scheduler implements ``dispatch`` (local, offload or reject on arrival) and may override ``bind``
(cloud accelerator for an offloaded request) and ``select`` (which queued request starts next).
``SlackFirst`` offloads a request when the projected upload plus cloud execution meets its deadline and
beats a crude estimate of local completion, and serves queues in deadline order.
"""
from xlis import Simulator
from xlis.sched import LOCAL, OFFLOAD, XLIS, Scheduler, compute_ia, ps_completion_times
from xlis.traces import poisson_arrivals

from quickstart import build_scenario


class SlackFirst(Scheduler):
    name = "SlackFirst"
    discipline = "edf"  # the default ``select`` then starts queued requests in deadline order

    def dispatch(self, sim, req):
        acc = sim.local[req.site]
        backlog = sum(r.work for r in acc.running) + sum(sim.solo[r.model, acc.type] for r in acc.queue)
        local_finish = sim.now + backlog / sim.K + sim.solo[req.model, acc.type]
        link = sim.uplinks[req.site]
        remaining = [f.bytes for f in link.flows] + [sim.payload[req.model]]
        upload_done = ps_completion_times(remaining, sim.capacity_estimate[req.site], sim.now)[-1]
        cloud_finish = upload_done + 2 * sim.delay + min(sim.solo[req.model, a.type] for a in sim.cloud)
        return OFFLOAD if cloud_finish <= req.deadline and cloud_finish < local_finish else LOCAL


if __name__ == "__main__":
    scenario = build_scenario()
    arrivals = poisson_arrivals(rate=140, duration=120, seed=0)
    for s in [compute_ia(scenario.slowdown), SlackFirst(), XLIS(scenario.slowdown)]:
        m = Simulator(scenario, s, arrivals, seed=0).run()
        print(f"{s.name:12s} SLO attainment {m['slo']:5.1f}%   offloaded {m['offload']:5.1f}%")
