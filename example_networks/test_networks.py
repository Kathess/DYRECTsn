#     This file is part of the DYnamic Reliable rEal-time Communication in Tsn (DYRECTsn) framework.
#     Licensed under the GNU Lesser General Public License v3 or later (see LICENSE).
"""
Small networks with round numbers for the Curve Inspector. Each returns (graph_state, flows, description, layout).

Common numbers: C = 100 Mbit/s, largest frame 1000 bit. Every flow sends 1000 bit per interval of 1 ms.
"""
from decimal import Decimal as D

from dynamic_reservation.environment.flow import Flow
from dynamic_reservation.environment.network import Network
from dynamic_reservation.reservation.fixedDelayModel import init_topology
from example_networks.scenarios import admit

C = D("100000000")
L = D("1000")
INF = D("1e300")


def _net(links, queues):
    net = Network()
    for a, b in links:
        net.create_link(a, b, queues, INF, C)
    return net.graph


def _flow(fid, src, dst, prio=None):
    return Flow(fid, src, [dst], 1000, "0.001", "0.002", 1000, priority=prio)


def t1_single_hop():
    """Talker 1 -> bridge 10 -> listener 2, one flow, one CBS queue, budget 50 µs."""
    gs = init_topology(graph=_net([(1, 10), (10, 2)], 1), delays=[D("0.00005")], max_packetsize=L)
    f = _flow("A", 1, 2)
    admit(f, gs, routing=1)
    layout = {1: (0.05, 0.5), 10: (0.5, 0.5), 2: (0.95, 0.5)}
    desc = "T1 · one flow, one hop: talker 1 → bridge 10 → listener 2, budget 50 µs, 100 Mbit/s."
    return gs, [f], desc, layout


def t2_merge():
    """Talkers 1 and 3 -> bridge 10 -> listener 2: two input links into one queue."""
    gs = init_topology(graph=_net([(1, 10), (3, 10), (10, 2)], 1), delays=[D("0.00005")], max_packetsize=L)
    fa, fb = _flow("A", 1, 2), _flow("B", 3, 2)
    admit(fa, gs, routing=1)
    admit(fb, gs, routing=1)
    layout = {1: (0.05, 0.2), 3: (0.05, 0.8), 10: (0.5, 0.5), 2: (0.95, 0.5)}
    return gs, [fa, fb], "T2 · two flows from two input links merge in one queue at 10 → 2.", layout


def t3_two_queues():
    """Two CBS queues on port 10->2: queue 0 (budget 50 µs) and queue 1 (budget 100 µs)."""
    gs = init_topology(graph=_net([(1, 10), (3, 10), (10, 2)], 2), delays=[D("0.00005"), D("0.0001")],
                       max_packetsize=L)
    fa, fb = _flow("A", 1, 2, prio=0), _flow("B", 3, 2, prio=1)
    admit(fa, gs, routing=1)
    admit(fb, gs, routing=1)
    layout = {1: (0.05, 0.2), 3: (0.05, 0.8), 10: (0.5, 0.5), 2: (0.95, 0.5)}
    desc = "T3 · two CBS queues on port 10 → 2: flow A in queue 0 (50 µs), flow B in queue 1 (100 µs)."
    return gs, [fa, fb], desc, layout


def t4_line():
    """Talker 1 -> 10 -> 11 -> 12 -> listener 2: the flow's burst grows by r·D per hop."""
    gs = init_topology(graph=_net([(1, 10), (10, 11), (11, 12), (12, 2)], 1), delays=[D("0.00005")],
                       max_packetsize=L)
    f = _flow("A", 1, 2)
    admit(f, gs, routing=1)
    layout = {1: (0.04, 0.5), 10: (0.3, 0.5), 11: (0.5, 0.5), 12: (0.7, 0.5), 2: (0.96, 0.5)}
    desc = "T4 · a line of three bridges: step through flow A hop by hop and watch its burst grow by r·D."
    return gs, [f], desc, layout


TEST_NETWORKS = {"t1": t1_single_hop, "t2": t2_merge, "t3": t3_two_queues, "t4": t4_line}
LABELS = {"t1": "T1 one hop", "t2": "T2 merge", "t3": "T3 two queues", "t4": "T4 line"}
