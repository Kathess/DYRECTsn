#     This file is part of the DYnamic Reliable rEal-time Communication in Tsn (DYRECTsn) framework.
#     Licensed under the GNU Lesser General Public License v3 or later (see LICENSE).
"""Example networks for the viewer. Each returns (graph_state, flows, description, layout)."""
from decimal import Decimal as D

from dynamic_reservation.environment.default_topologies import example_topology
from dynamic_reservation.environment.flow import Flow
from dynamic_reservation.reservation.fixedDelayModel import init_topology, add_flow

# Hand layout of example_topology (bridges 1, 2, 3; devices 11, 22, 33, 44, 111, 222), x right, y down.
EXAMPLE_LAYOUT = {1: (0.30, 0.25), 2: (0.70, 0.25), 3: (0.50, 0.70),
                  11: (0.05, 0.05), 111: (0.05, 0.45), 22: (0.95, 0.05), 44: (0.95, 0.45),
                  33: (0.30, 0.98), 222: (0.70, 0.98)}


def admit(flow, graph_state, routing):
    """add_flow, but first note which parts the user gave, so the viewer can tell input from result."""
    flow.given_paths = bool(flow.paths)
    flow.given_frer = bool(flow.srf_config)
    return add_flow(flow, graph_state, routing=routing)


def demo():
    """optimization/demo_call.py with fixed budgets [260, 150, 10] us (skip=True), 100 Mbit/s, 3 CBS queues."""
    graph, *_ = example_topology(linkrate=D("100000000"), nrCBSqueues=3)
    gs = init_topology(graph=graph, delays=[D(x) / D(100000) for x in (26, 15, 1)],
                       max_packetsize=D("12240"), constant_priority=False)
    f1 = Flow('F1', 22, [44], 1156, 2500e-6, 1e-3, 1156, priority=1)
    f2 = Flow('F2', 22, [33, 44, 222], 608, 5000e-6, 1e-3, 608, frames_per_interval=2)
    f3 = Flow('F3', 11, [33], 608, 125e-6, 5e-3, 1216, frames_per_interval=2, redundancy=True)
    f1.paths = [[(22, 2, 1), (2, 44, 1)]]
    f2.paths = [[(22, 2, 0), (2, 44, 0)], [(22, 2, 0), (2, 3, 0), (3, 33, 0)], [(22, 2, 0), (2, 3, 0), (3, 222, 0)]]
    f3.paths = [[(11, 1, 0), (1, 2, 0), (2, 3, 0), (3, 33, 0)], [(11, 1, 0), (1, 3, 0), (3, 33, 0)]]
    f3.srf_config = {'start_node': 1, 'end_node': 3}
    flows = [f2, f1, f3]
    for fl in flows:
        admit(fl, gs, routing=1)
    return gs, flows, ("Demo from demo_call.py with fixed delay budgets 260 / 150 / 10 µs per queue, "
                       "100 Mbit/s links, user-given paths."), EXAMPLE_LAYOUT


def _seven_flows(specs):
    """1 Gbit/s, 3 queues with budgets 50 / 100 / 150 µs, 25 % best-effort share, 200 kbit buffers, routing by load."""
    graph, *_ = example_topology(linkrate=D("1000000000"), queuesize=D("200000"), nrCBSqueues=3)
    gs = init_topology(graph=graph, delays=[D("0.00005"), D("0.0001"), D("0.00015")],
                       besteffort_perc=D("0.25"), max_packetsize=D("12240"))
    flows = []
    for fid, src, sinks, bits, tau, dl, frame, n, prio, red in specs:
        fl = Flow(fid, src, sinks, bits, tau, dl, frame, priority=prio, frames_per_interval=n, redundancy=red)
        admit(fl, gs, routing=2)
        flows.append(fl)
    return gs, flows


def auto():
    """Only requirements are given: DYRECTsn chooses every path, the priority on every hop and every idle slope."""
    gs, flows = _seven_flows([
        ("ctrl-1", 11, [33], 1216, "0.0005", "0.0002", 1216, 1, None, False),
        ("ctrl-2", 22, [33], 1216, "0.0005", "0.0002", 1216, 1, None, False),
        ("video", 111, [44], 48000, "0.002", "0.002", 12000, 4, None, False),
        ("audio-mc", 22, [33, 44, 222], 2432, "0.001", "0.0004", 1216, 2, None, False),
        ("safety", 11, [44], 1216, "0.00025", "0.002", 1216, 1, None, True),
        ("bulk", 111, [222], 96000, "0.005", "0.005", 12000, 8, None, False),
        ("sensor", 222, [11], 672, "0.0001", "0.0003", 672, 1, None, False),
    ])
    return gs, flows, ("Only the requirements of seven flows are given. DYRECTsn chooses the paths, the priority on "
                       "every hop and the idle slopes: 1 Gbit/s, budgets 50 / 100 / 150 µs per queue, "
                       "25 % kept for best effort."), EXAMPLE_LAYOUT


def mixed():
    """Automatic routing; four flows come with a user-given priority."""
    gs, flows = _seven_flows([
        ("ctrl-1", 11, [33], 1216, "0.0005", "0.0005", 1216, 1, 0, False),
        ("ctrl-2", 22, [33], 1216, "0.0005", "0.0005", 1216, 1, 0, False),
        ("video", 111, [44], 48000, "0.002", "0.002", 12000, 4, None, False),
        ("audio-mc", 22, [33, 44, 222], 2432, "0.001", "0.001", 1216, 2, 1, False),
        ("safety", 11, [44], 1216, "0.00025", "0.002", 1216, 1, None, True),
        ("bulk", 111, [222], 96000, "0.005", "0.005", 12000, 8, None, False),
        ("sensor", 222, [11], 672, "0.0001", "0.0005", 672, 1, 0, False),
    ])
    return gs, flows, ("Seven flows, routing by load, four of them with a user-given priority: 1 Gbit/s, "
                       "budgets 50 / 100 / 150 µs per queue, 25 % kept for best effort, 200 kbit buffers."), \
        EXAMPLE_LAYOUT


SCENARIOS = {"auto": auto, "demo": demo, "mixed": mixed}
