#     This file is part of the DYnamic Reliable rEal-time Communication in Tsn (DYRECTsn) framework.
#     Licensed under the GNU Lesser General Public License v3 or later (see LICENSE).
"""
Export the state of a DYRECTsn network (after admitting flows) as JSON for the viewer.

All network-calculus values (idle slopes, latency T, delay bound, backlog bound) are taken from the
framework's own objects and methods, not recomputed here, so the illustration shows what the code
computes. Only the drawing itself (curve shapes, where a maximum is reached) is done in the viewer.
"""
from decimal import Decimal as D

import networkx as nx

BIG = D("1e299")  # queue sizes at or above this are treated as unlimited


def f(x):
    """Decimal -> float for plotting; None/inf -> None."""
    if x is None:
        return None
    x = D(x)
    if x.is_infinite() or x.is_nan():
        return None
    return float(x)


def _layout(simple, seed=7):
    """Fallback layout, scaled to [0, 1]; the example networks all pass a fixed layout."""
    pos = nx.spring_layout(simple, seed=seed, iterations=300)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    sx = (max(xs) - min(xs)) or 1
    sy = (max(ys) - min(ys)) or 1
    return {n: ((p[0] - min(xs)) / sx, (p[1] - min(ys)) / sy) for n, p in pos.items()}


def _flow_hop_curves(graph, flow):
    """
    The flow's own arrival curve at every hop of every path, computed with the framework's functions
    exactly as check_path does: get_tsn_arrival at the talker, then CBS_system.arrivaloutput, which
    shifts the curve left by the hop's delay budget (only if interval < deadline).
    Returns, per path, a list of kink lists [[x, y, r], ...] (one per hop).
    """
    from dynamic_reservation.network_calculus.arithmetic_helper_functions import get_tsn_arrival

    out = []
    for path in flow.paths:
        curves = []
        u0, v0, p0 = path[0]
        curr, _ = get_tsn_arrival(C=graph[u0][v0][p0]["rate_out"], flow=flow)
        for i, (u, v, p) in enumerate(path):
            curves.append([[f(x), f(y), f(r)] for x, y, r in curr])
            if i < len(path) - 1:
                edge = graph[u][v][p]
                curr, _, _ = edge["CBS"].arrivaloutput(queue=p, arrival=[tuple(k) for k in curr],
                                                       delay=edge["delay"],
                                                       burstinessincrease=flow.sending_interval < flow.deadline)
        out.append(curves)
    return out


def _frer_value(v):
    if isinstance(v, D):
        return f(v)
    if hasattr(v, "__float__") and not isinstance(v, bool):
        return float(v)
    return v


def _uniq(values):
    return sorted({f(v) for v in values}, key=lambda x: (x is None, x))


def export_state(graph_state, flows, description, layout=None):
    """Only the fields viz/viewer.html reads. 'network' and each flow's 'given_*'/'priority' are the user's input;
    paths (with the priority per hop), idle slopes, bounds and admission are what the framework computed."""
    graph = graph_state["graph"]
    sources = {fl.source for fl in flows}
    sinks = {s for fl in flows for s in fl.sinks}
    simple = nx.Graph(nx.DiGraph(graph))
    pos = layout or _layout(simple)

    nodes = []
    for n in sorted(simple.nodes, key=repr):
        end_device = simple.degree(n) == 1 or n in sources or n in sinks
        nodes.append({"id": str(n), "x": pos[n][0], "y": pos[n][1], "kind": "end" if end_device else "bridge"})

    queues = []
    links = {}
    # CBS ports (not the talkers' own ports): the network settings the user chose
    cbs_ports = [(p, e) for u, v, p, e in graph.edges(keys=True, data=True) if simple.degree(u) > 1]
    network = {
        "rates": _uniq(e["CBS"].linkrate for _, e in cbs_ports),
        "queues": sorted({len(e["CBS"].slopes) for _, e in cbs_ports}),
        "budgets": [_uniq(e["delay"] for p, e in cbs_ports if p == k)
                    for k in range(max((len(e["CBS"].slopes) for _, e in cbs_ports), default=0))],
        "be_share": _uniq(e["CBS"].be_slope / e["CBS"].linkrate for _, e in cbs_ports),
        "max_be_frame": _uniq(e["CBS"].maxpacket_be for _, e in cbs_ports),
        "buffer": sorted({None if e["CBS"].queuesize >= BIG else f(e["CBS"].queuesize) for _, e in cbs_ports},
                         key=lambda x: (x is None, x)),
    }
    for (u, v, p) in sorted(graph.edges(keys=True), key=repr):
        e = graph[u][v][p]
        cbs = e["CBS"]
        lk = tuple(sorted((str(u), str(v))))
        links.setdefault(lk, {"a": lk[0], "b": lk[1], "ports": {}})
        port = links[lk]["ports"].setdefault(f"{u}->{v}", {
            "from": str(u), "to": str(v), "talker": u in sources and simple.degree(u) == 1})
        port["util"] = f(sum(cbs.slopes) / (cbs.linkrate - cbs.be_slope)) if cbs.linkrate > cbs.be_slope else None
        if not e["flows"] and cbs.slopes[p] == 0:
            continue
        talker = port["talker"]
        I = cbs.slopes[p]
        q = {
            "id": f"{u}-{v}-{p}", "u": str(u), "v": str(v), "p": p,
            "talker": talker,
            "rate": f(cbs.linkrate),
            "buffer": None if cbs.queuesize >= BIG else f(cbs.queuesize),
            "budget": f(e["delay"]),
            "slope": f(I), "slopes": [f(s) for s in cbs.slopes],
            "flows": [str(x) for x in e["flows"]],
            "arrival": [[f(x), f(y), f(r)] for x, y, r in cbs.arrivalpoints],
        }
        if talker:
            # the code models the talker by its link rate: delay = alpha(0) / C (get_talker_delay)
            q["T"] = 0.0
            q["delay"] = f(cbs.get_talker_delay()) if cbs.arrivalpoints else None
            q["backlog"] = None
        elif I > 0:
            q["T"] = f(cbs.vmax[p] / I)          # latency of the rate-latency service curve
            q["delay"] = f(cbs.getdelay(p))       # cbs.getdelay
            q["backlog"] = f(cbs.getbacklog(p))   # cbs.getbacklog
        else:
            q["T"] = q["delay"] = q["backlog"] = None
        queues.append(q)

    flow_out = []
    for fl in flows:
        hop_curves = _flow_hop_curves(graph, fl) if fl.paths else []
        flow_out.append({
            "id": str(fl.flowID), "source": str(fl.source), "sinks": [str(s) for s in fl.sinks],
            "bits": f(fl.data_per_interval), "interval": f(fl.sending_interval), "deadline": f(fl.deadline),
            "frame": f(fl.max_frame_size), "frames": fl.frames_per_interval,
            "priority": fl.priority, "given_paths": getattr(fl, "given_paths", False),
            "given_frer": getattr(fl, "given_frer", False),
            "redundancy": bool(fl.redundancy), "reserved": str(fl.flowID) in [str(x) for x in graph_state["reserved_flows"]],
            "paths": [[[str(a), str(b), c] for a, b, c in path] for path in fl.paths],
            "hop_curves": hop_curves,
            "budget_delays": [f(x) for x in fl.budget_path_delays],
            "current_delays": [f(x) for x in fl.path_delays],
            "frer": {k: _frer_value(v) for k, v in fl.srf_config.items()},
        })

    return {"description": description, "network": network,
            "nodes": nodes, "links": list(links.values()), "queues": queues, "flows": flow_out}
