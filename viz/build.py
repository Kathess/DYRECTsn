#     This file is part of the DYnamic Reliable rEal-time Communication in Tsn (DYRECTsn) framework.
#     Licensed under the GNU Lesser General Public License v3 or later (see LICENSE).
"""
DYRECTsn Curve Inspector: builds one self-contained HTML page (no server, works offline) that shows, for
the example networks, every queue's arrival curve, rate-latency service curve, delay and backlog bounds and
the flows' curves hop by hop. All values come from the framework itself (viz/export.py).

Usage (from the repository root):
    python3 viz/build.py            ->  viz/out/dyrectsn_curve_inspector.html
    python3 viz/build.py --open     ->  the same, then opens it in the default browser
"""
import argparse
import json
import pathlib
import sys
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.export import export_state  # noqa: E402
from example_networks.scenarios import SCENARIOS  # noqa: E402
from example_networks.test_networks import TEST_NETWORKS, LABELS as TEST_LABELS  # noqa: E402

LABELS = {"auto": "Requirements only", "demo": "Demo network", "mixed": "Given priorities", **TEST_LABELS}


def build(out_path=ROOT / "viz" / "out" / "dyrectsn_curve_inspector.html"):
    nets = {}
    for key, fn in {**TEST_NETWORKS, **SCENARIOS}.items():
        gs, flows, desc, layout = fn()
        nets[key] = export_state(gs, flows, desc, layout)
        nets[key]["label"] = LABELS.get(key, key)
    data = {"groups": [{"label": "Examples", "items": list(SCENARIOS)},
                       {"label": "Test networks", "items": list(TEST_NETWORKS)}],
            "nets": nets}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (ROOT / "viz" / "viewer.html").read_text(encoding="utf-8").replace("/*__DATA__*/", payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Build the DYRECTsn Curve Inspector page.")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--out", type=pathlib.Path, help="output file (default viz/out/dyrectsn_curve_inspector.html)")
    a = ap.parse_args()
    path = build(a.out) if a.out else build()
    print(path)
    if a.open:
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
