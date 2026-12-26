"""entry5.py — grow a slime-mould starting network, then fix its three scores to
fixed targets (cut off, detour, people near), trim once, and write network.json.

Reads a stripped city.json (people + peaks) on argv[1], writes network.json on
argv[2]. No cities/ folder, no internet, fixed seed.
"""
import json, sys, math
from collections import deque
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
import networkx as nx

PEOPLE = 0.75
DETOUR = 1.40
CUT_OFF = 0.03

# blob.py's settings — keep exactly.
FOOD, FLOW, SEED, MU, STEPS, DT, HALF = 110, 3.0, 1, 1.8, 240, 0.5, 30.0


def food(people, peaks):
    X, F = np.array(people, float), np.array(peaks, float)
    for x in X[np.argsort(-X[:, 2], kind="stable")]:
        if len(F) >= FOOD:
            break
        if np.hypot(*(F - x[:2]).T).min() > 1.4:
            F = np.vstack([F, x[:2]])
    return F


def grow(P):
    k, rng = len(P), np.random.default_rng(SEED)
    pts = [(x, y) for r, y in enumerate(np.arange(-HALF, HALF + 1, 3 ** .5 / 2))
           for x in np.arange(-HALF + (r % 2) / 2, HALF + 1, 1.0)]
    pts = np.clip(np.array(pts) + rng.uniform(-.25, .25, (len(pts), 2)), -HALF, HALF)
    X = np.vstack([P, pts[cKDTree(P).query(pts)[0] > .5]]); n = len(X)
    e = np.array(sorted({(min(a, b), max(a, b)) for t in Delaunay(X).simplices
                         for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}))
    L = np.hypot(*(X[e[:, 0]] - X[e[:, 1]]).T); e, L = e[L < 2.5], L[L < 2.5]
    D, (i, j), g = 1 + .01 * rng.standard_normal(len(e)), e.T, n - 1
    B = np.zeros((g, k)); B[:k] = -FLOW / (k - 1); B[np.arange(k), np.arange(k)] = FLOW
    leak = coo_matrix((np.full(g, 1e-12), (range(g), range(g))), shape=(g, g))
    for _ in range(STEPS):
        w = D / L
        A = coo_matrix((np.r_[-w, -w, w, w], (np.r_[i, j, i, j], np.r_[j, i, i, j])),
                       shape=(n, n)).tocsr()[:g, :g]
        p = np.zeros((n, k)); p[:g] = splu((A + leak).tocsc()).solve(B)
        q = np.abs(w[:, None] * (p[i] - p[j])) ** MU
        D = D + DT * ((q / (1 + q)).mean(axis=1) - D)
    return X, e[D > 1e-3]


def build_graph(nodes, links):
    G = nx.Graph()
    for i, p in enumerate(nodes):
        G.add_node(i, xy=(float(p[0]), float(p[1])))
    for a, b in links:
        d = math.dist(nodes[a], nodes[b])
        G.add_edge(a, b, km=d)
    return G


def measures(nodes, links, peaks, people):
    """Return (people_near, detour, cut_off), the same maths as kit/check.py."""
    G = build_graph(nodes, links)
    G = G.subgraph(nx.node_connected_component(G, peaks[0])).copy()
    track = list(G.edges())
    length = sum(G[u][v]["km"] for u, v in track)
    # people near
    pts = []
    for u, v in track:
        p = np.array(G.nodes[u]["xy"]); q = np.array(G.nodes[v]["xy"])
        m = max(2, int(math.dist(p, q) / 0.05) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    X = np.asarray(people, float)
    near = cKDTree(np.vstack(pts)).query(X[:, :2])[0] <= 1.0
    people_near = float(X[near, 2].sum() / X[:, 2].sum())
    # detour
    n = len(peaks)
    det = []
    for i in range(n):
        d = nx.single_source_dijkstra_path_length(G, peaks[i], weight="km")
        for j in range(i + 1, n):
            det.append(d[peaks[j]] / math.dist(nodes[peaks[i]], nodes[peaks[j]]))
    detour = float(np.mean(det))
    # cut off
    H = nx.Graph(); H.add_nodes_from(G); H.add_edges_from(G.edges)
    A, low = set(peaks), 0.0
    bridges = list(nx.bridges(H))
    H.remove_edges_from(bridges)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for a in A:
        held[part[a]] += 1
    for u, v in bridges:
        T.add_edge(part[u], part[v], km=G[u][v]["km"])
    for c in nx.connected_components(T):
        root = next(iter(c)); below = {}; total = sum(held[i] for i in c)
        order = list(nx.dfs_postorder_nodes(T, root))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total:
                    low += T[u][par[u]]["km"]
    cut_off = float(low / length) if length > 0 else 0.0
    return people_near, detour, cut_off


def _peak_component(nodes, links, peaks):
    adj = {}
    for a, b in links:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = {peaks[0]}; stack = [peaks[0]]
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v); stack.append(v)
    return seen


def stranding_bridges(nodes, links, peaks):
    """Return (cut_off, list_of_(length, u, v)) for bridges whose break strands a peak."""
    G = build_graph(nodes, links)
    G = G.subgraph(nx.node_connected_component(G, peaks[0])).copy()
    A = set(peaks)
    length = sum(G[u][v]["km"] for u, v in G.edges())
    G = prune_leaves(G, peaks)
    H = nx.Graph(); H.add_nodes_from(G); H.add_edges_from(G.edges)
    bridges = list(nx.bridges(H))
    H2 = H.copy(); H2.remove_edges_from(bridges)
    part = {u: i for i, c in enumerate(nx.connected_components(H2)) for u in c}
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for a in A:
        if a in part:
            held[part[a]] += 1
    t2orig = {}
    for u, v in bridges:
        pu, pv = part[u], part[v]
        T.add_edge(pu, pv)
        t2orig[(min(pu, pv), max(pu, pv))] = (u, v, G[u][v]["km"])
    low = 0.0
    strand = []
    for c in nx.connected_components(T):
        root = next(iter(c)); below = {}; total = sum(held[i] for i in c)
        order = list(nx.dfs_postorder_nodes(T, root))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total:
                    key = (min(u, par[u]), max(u, par[u]))
                    uu, vv, ln = t2orig[key]
                    low += ln
                    strand.append((ln, uu, vv))
    strand.sort(key=lambda x: -x[0])
    return (float(low / length) if length > 0 else 0.0), strand


def bridge_sides(nodes, links, u, v):
    adj = {}
    for a, b in links:
        if (a == u and b == v) or (a == v and b == u):
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = {u}; stack = [u]
    while stack:
        x = stack.pop()
        for y in adj.get(x, ()):
            if y not in seen:
                seen.add(y); stack.append(y)
    return seen


def shortest_cross_link(nodes, A, B, exclude):
    u, v = exclude
    Bs = sorted(B); As = sorted(A)
    if not Bs or not As:
        return None
    tree = cKDTree(np.array([nodes[i] for i in Bs]))
    pts = np.array([nodes[i] for i in As])
    d, idx = tree.query(pts, k=2)
    if d.ndim == 1:
        d = d[:, None]; idx = idx[:, None]
    best_d = float('inf'); best = None
    for ai, a in enumerate(As):
        for k in range(d.shape[1]):
            b = Bs[idx[ai, k]]
            if (a, b) == (u, v) or (a, b) == (v, u):
                continue
            if d[ai, k] < best_d:
                best_d = d[ai, k]; best = (a, b)
    return best


def detour_worst(nodes, links, peaks):
    G = build_graph(nodes, links)
    G = G.subgraph(nx.node_connected_component(G, peaks[0])).copy()
    G = prune_leaves(G, peaks)
    n = len(peaks)
    vals = []; wv = -1.0; worst = (0, 1)
    for i in range(n):
        d = nx.single_source_dijkstra_path_length(G, peaks[i], weight="km")
        for j in range(i + 1, n):
            v = d[peaks[j]] / math.dist(nodes[peaks[i]], nodes[peaks[j]])
            vals.append(v)
            if v > wv:
                wv = v; worst = (i, j)
    return float(np.mean(vals)), worst


def peaks_connected(nodes, links, peaks):
    adj = {}
    for a, b in links:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = {peaks[0]}; stack = [peaks[0]]
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v); stack.append(v)
    return all(p in seen for p in peaks)


def people_near_only(nodes, links, people):
    G = build_graph(nodes, links)
    G = G.subgraph(nx.node_connected_component(G, 0)).copy()
    pts = []
    for u, v in G.edges():
        p = np.array(G.nodes[u]["xy"]); q = np.array(G.nodes[v]["xy"])
        m = max(2, int(math.dist(p, q) / 0.05) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    X = np.asarray(people, float)
    near = cKDTree(np.vstack(pts)).query(X[:, :2])[0] <= 1.0
    return float(X[near, 2].sum() / X[:, 2].sum())


def best_spur(nodes, links, people, comp_nodes):
    pts = []
    for a, b in links:
        p = np.array(nodes[a], float); q = np.array(nodes[b], float)
        m = max(2, int(math.dist(p, q) / 0.05) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    X = np.asarray(people, float)
    if not pts:
        return None
    dists = cKDTree(np.vstack(pts)).query(X[:, :2])[0]
    unc = np.where(dists > 1.0)[0]
    if len(unc) == 0:
        return None
    comp_list = sorted(comp_nodes)
    tree = cKDTree(np.array([nodes[i] for i in comp_list]))
    d, idx = tree.query(X[unc, :2])
    ratio = X[unc, 2] / np.maximum(d, 1e-9)
    b = int(np.argmax(ratio))
    cell = X[unc[b]]
    return (float(cell[0]), float(cell[1])), comp_list[idx[b]]


def link_cells(nodes, a, b, tree):
    p = np.array(nodes[a], float); q = np.array(nodes[b], float)
    L = np.linalg.norm(q - p)
    m = max(2, int(L / 0.5) + 1)
    pts = p + (q - p) * np.linspace(0, 1, m)[:, None]
    flat = []
    for x in tree.query_ball_point(pts, 1.0):
        flat.extend(x)
    return np.unique(np.array(flat, dtype=np.int64))


def detour_cutoff(nodes, links, peaks):
    dt, _ = detour_worst(nodes, links, peaks)
    co, _ = stranding_bridges(nodes, links, peaks)
    return dt, co


def prune_leaves(G, peaks):
    ps = set(peaks)
    stack = [u for u in list(G.nodes()) if G.degree(u) <= 1 and u not in ps]
    while stack:
        u = stack.pop()
        if u not in G:
            continue
        nbs = list(G[u])
        G.remove_node(u)
        for v in nbs:
            if v in G and G.degree(v) <= 1 and v not in ps:
                stack.append(v)
    return G


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    people = city["people"]
    peaks = city["peaks"]
    X, e = grow(food(people, peaks))
    nodes = X.tolist()
    links = [[int(a), int(b)] for a, b in e]
    peak_ids = list(range(len(peaks)))
    keep = sorted(_peak_component(nodes, links, peak_ids))
    new = {o: i for i, o in enumerate(keep)}
    nodes = [nodes[o] for o in keep]
    links = [[new[a], new[b]] for a, b in links if a in new]

    # 1. cut off
    while True:
        co, sb = stranding_bridges(nodes, links, peak_ids)
        if co <= CUT_OFF or not sb:
            break
        ln, u, v = sb[0]
        A = bridge_sides(nodes, links, u, v)
        B = set(range(len(nodes))) - A
        pair = shortest_cross_link(nodes, A, B, (u, v))
        if pair is None:
            break
        links.append(list(pair))

    # 2. detour
    while True:
        dt, (i, j) = detour_worst(nodes, links, peak_ids)
        if dt <= DETOUR:
            break
        a, b = peak_ids[i], peak_ids[j]
        if [a, b] in links or [b, a] in links:
            break
        links.append([a, b])

    # 3. people (incremental coverage)
    Xp = np.asarray(people, float)
    total_pop = float(Xp[:, 2].sum())
    ptree = cKDTree(Xp[:, :2])
    cov_count = np.zeros(len(Xp), dtype=np.int32)
    for a, b in links:
        for c in link_cells(nodes, a, b, ptree):
            cov_count[c] += 1
    covered_pop = float(Xp[cov_count > 0, 2].sum())
    comp = _peak_component(nodes, links, peak_ids)
    while covered_pop / total_pop < PEOPLE:
        unc = np.where(cov_count == 0)[0]
        if len(unc) == 0:
            break
        comp_list = sorted(comp)
        tree = cKDTree(np.array([nodes[i] for i in comp_list]))
        d, idx = tree.query(Xp[unc, :2])
        ratio = Xp[unc, 2] / np.maximum(d, 1e-9)
        b = int(np.argmax(ratio))
        cx, cy = float(Xp[unc[b], 0]), float(Xp[unc[b], 1])
        ni = comp_list[idx[b]]
        nodes.append([cx, cy])
        new_node = len(nodes) - 1
        links.append([new_node, ni])
        comp.add(new_node)
        for c in link_cells(nodes, new_node, ni, ptree):
            cov_count[c] += 1
            if cov_count[c] == 1:
                covered_pop += float(Xp[c, 2])

    # 4. trim once (incremental coverage + short-circuit)
    snapshot = sorted(links, key=lambda e: -math.dist(nodes[e[0]], nodes[e[1]]))
    for a, b in snapshot:
        k = next((x for x, (p, q) in enumerate(links)
                  if (p == a and q == b) or (p == b and q == a)), None)
        if k is None:
            continue
        links.pop(k)
        cells_ab = link_cells(nodes, a, b, ptree)
        for c in cells_ab:
            cov_count[c] -= 1
            if cov_count[c] == 0:
                covered_pop -= float(Xp[c, 2])
        left = _peak_component(nodes, links, peak_ids)
        ok = all(p in left for p in peak_ids) and all(x in left for x, _ in links)
        if ok and covered_pop / total_pop >= PEOPLE:
            dt, co = detour_cutoff(nodes, links, peak_ids)
            if dt <= DETOUR and co <= CUT_OFF:
                continue
        links.insert(k, [a, b])
        for c in cells_ab:
            if cov_count[c] == 0:
                covered_pop += float(Xp[c, 2])
            cov_count[c] += 1

    json.dump({"nodes": nodes, "links": links, "peaks": peak_ids},
              open(sys.argv[2], "w"))
