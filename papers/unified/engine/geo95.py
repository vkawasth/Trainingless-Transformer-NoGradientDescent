#!/usr/bin/env python3
"""Study 95, stage 0: the held-out tiling. Real topology of the contiguous United States (us-atlas 3.0.1, states-10m.json,
U.S. Census cartographic boundaries). Writes truth95.json (HELD OUT: read only by the generator and the final comparator) and
public95.json (state list and the Census division hierarchy H, which the decision maker and country maker may read).
"""
import json, hashlib
from collections import defaultdict
topo = json.load(open("states-10m.json"))
tr = topo["transform"]; sc, tl = tr["scale"], tr["translate"]
arcs = []
for a in topo["arcs"]:
    x = y = 0; pts = []
    for dx, dy in a:
        x += dx; y += dy; pts.append((x, y))
    arcs.append(pts)
DIVISION = {
 "New England": ["09", "23", "25", "33", "44", "50"], "Middle Atlantic": ["34", "36", "42"],
 "East North Central": ["17", "18", "26", "39", "55"], "West North Central": ["19", "20", "27", "29", "31", "38", "46"],
 "South Atlantic": ["10", "11", "12", "13", "24", "37", "45", "51", "54"], "East South Central": ["01", "21", "28", "47"],
 "West South Central": ["05", "22", "40", "48"], "Mountain": ["04", "08", "16", "30", "32", "35", "49", "56"],
 "Pacific": ["06", "41", "53"]}
contig = {s for v in DIVISION.values() for s in v}
geoms = [g for g in topo["objects"]["states"]["geometries"] if g["id"] in contig]
name = {g["id"]: g["properties"]["name"] for g in geoms}
assert len(geoms) == 49, len(geoms)
def flat(arcsets):
    out = []
    if isinstance(arcsets, int):
        return [arcsets]
    for x in arcsets:
        out += flat(x)
    return out
arc_users = defaultdict(set)
for g in geoms:
    for i in flat(g["arcs"]):
        arc_users[i if i >= 0 else ~i].add(g["id"])
def arclen(i):
    p = arcs[i]; return sum(((p[k + 1][0] - p[k][0]) ** 2 + (p[k + 1][1] - p[k][1]) ** 2) ** 0.5 for k in range(len(p) - 1))
border_len = defaultdict(float)
degenerate = []
for i, us in arc_users.items():
    if len(us) == 2:
        a, b = sorted(us); border_len[(a, b)] += arclen(i)
    elif len(us) >= 3:
        # topology artifact: a (near-)zero-length arc at a junction shared by 3+ states; treated as part of the junction, not a border
        degenerate.append((i, sorted(us), arclen(i)))
adj = sorted(k for k, v in border_len.items() if v > 0)
# vertices: arc endpoints; incident states = users of arcs ending there
vert = defaultdict(set)
for i, us in arc_users.items():
    for p in (arcs[i][0], arcs[i][-1]):
        vert[p] |= us
junctions = sorted({tuple(sorted(v)) for p, v in vert.items() if len(v) >= 3})
tri = [j for j in junctions if len(j) == 3]; quad = [j for j in junctions if len(j) >= 4]
# point contacts: pairs sharing a vertex but no border
pc = sorted({(a, b) for j in junctions for a in j for b in j if a < b and (a, b) not in border_len})
# bridges of the adjacency graph
import networkx as nx
G = nx.Graph(); G.add_nodes_from(contig); G.add_edges_from(adj)
bridges = sorted(tuple(sorted(e)) for e in nx.bridges(G))
truth = {"source": "us-atlas 3.0.1 states-10m.json (Census cartographic boundaries), contiguous 48 states + DC",
         "states": sorted(contig), "names": name, "adjacency": adj, "border_length": {f"{a}-{b}": v for (a, b), v in border_len.items()},
         "tripoints": tri, "quadripoints": quad, "point_contacts": pc, "bridges": bridges,
         "degenerate_arcs": degenerate, "planar_faces_check": {"V": len(contig), "E": len(adj)}}
public = {"states": sorted(contig), "names": name, "division": {s: d for d, v in DIVISION.items() for s in v}}
json.dump(truth, open("truth95.json", "w"), indent=1); json.dump(public, open("public95.json", "w"), indent=1)
print("states", len(contig), "borders", len(adj), "tripoints", len(tri), "quadripoints", [[name[s] for s in q] for q in quad])
print("point contacts", [(name[a], name[b]) for a, b in pc]); print("bridges", [(name[a], name[b]) for a, b in bridges])
print("degenerate arcs", [(i, [name[x] for x in us], L) for i, us, L in degenerate])
print("sha256 truth95.json", hashlib.sha256(open("truth95.json", "rb").read()).hexdigest())
