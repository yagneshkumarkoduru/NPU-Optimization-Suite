"""Ising engine on a compiler mapping subproblem: two-chiplet operator partitioning.

Problem (spatial dataflow on two dies, weights stationary, all operators resident): assign
every operator of a network graph to die 0 or 1 so that the die-to-die traffic (bytes of the
activation tensors whose producer and consumer sit on different dies) is minimal, subject to
a compute balance |FLOPs(die 0) - FLOPs(die 1)| <= tol * total FLOPs.

Ising form: s_u in {-1, +1}; traffic = sum_e w_e (1 - s_u s_v) / 2 and the balance enters as a
penalty lam * (sum_u c_u s_u)^2 with c_u the normalized FLOPs. Minimizing
sum_{u<v} (2 lam c_u c_v - w_uv / 2) s_u s_v is a Max-Cut on the dense weight matrix
W'_uv = 2 lam c_u c_v - w_uv / 2, solved with the in-house SB engine (ising_gpu). lam is swept
and the best feasible partition is kept.

Baselines: the exact optimum of the constrained problem (CP-SAT, used only as a reference
solver), the best contiguous split in topological order (the usual pipeline cut), and
Kernighan-Lin bisection (networkx, baseline only).

Graphs (batch 1, fp32 activations): BERT-base (12 encoder layers, sequence 128), ViT-B/16
(12 layers, 197 tokens) and ResNet-50 v1 (224x224); FLOPs and tensor sizes from the layer
shapes. Label: MODEL (traffic is analytical), solve times MEASURED.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time
from datetime import datetime, timezone

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402


def transformer_graph(layers, seq, hidden, ffn, heads, name):
    nodes, edges = [], []

    def add(nm, flops):
        nodes.append((nm, float(flops)))
        return len(nodes) - 1

    act = seq * hidden * 4
    prev = add("embed", seq * hidden)
    for l in range(layers):
        q = add(f"L{l}.q", 2 * seq * hidden * hidden)
        k = add(f"L{l}.k", 2 * seq * hidden * hidden)
        v = add(f"L{l}.v", 2 * seq * hidden * hidden)
        for x in (q, k, v):
            edges.append((prev, x, act))
        s = add(f"L{l}.qk", 2 * seq * seq * hidden)
        edges += [(q, s, act), (k, s, act)]
        sm = add(f"L{l}.softmax", 5 * heads * seq * seq)
        edges.append((s, sm, heads * seq * seq * 4))
        pv = add(f"L{l}.pv", 2 * seq * seq * hidden)
        edges += [(sm, pv, heads * seq * seq * 4), (v, pv, act)]
        o = add(f"L{l}.out", 2 * seq * hidden * hidden)
        edges.append((pv, o, act))
        ln1 = add(f"L{l}.add_ln1", 8 * seq * hidden)
        edges += [(o, ln1, act), (prev, ln1, act)]
        f1 = add(f"L{l}.ffn1", 2 * seq * hidden * ffn)
        edges.append((ln1, f1, act))
        g = add(f"L{l}.gelu", 8 * seq * ffn)
        edges.append((f1, g, seq * ffn * 4))
        f2 = add(f"L{l}.ffn2", 2 * seq * ffn * hidden)
        edges.append((g, f2, seq * ffn * 4))
        ln2 = add(f"L{l}.add_ln2", 8 * seq * hidden)
        edges += [(f2, ln2, act), (ln1, ln2, act)]
        prev = ln2
    return name, nodes, edges


def resnet50_graph():
    nodes, edges = [], []

    def add(nm, flops):
        nodes.append((nm, float(flops)))
        return len(nodes) - 1

    H = 112
    stem = add("stem", 2 * 112 * 112 * 64 * 3 * 49)
    pool = add("maxpool", 56 * 56 * 64 * 9)
    edges.append((stem, pool, 112 * 112 * 64 * 4))
    prev, cin, H = pool, 64, 56
    for stage, (blocks, width) in enumerate([(3, 64), (4, 128), (6, 256), (3, 512)]):
        for b in range(blocks):
            stride = 2 if (b == 0 and stage > 0) else 1
            Ho = H // stride
            cout = width * 4
            a = add(f"s{stage}b{b}.c1", 2 * H * H * cin * width)
            edges.append((prev, a, H * H * cin * 4))
            c2 = add(f"s{stage}b{b}.c2", 2 * Ho * Ho * width * width * 9)
            edges.append((a, c2, H * H * width * 4))
            c3 = add(f"s{stage}b{b}.c3", 2 * Ho * Ho * width * cout)
            edges.append((c2, c3, Ho * Ho * width * 4))
            if b == 0:
                ds = add(f"s{stage}b{b}.down", 2 * Ho * Ho * cin * cout)
                edges.append((prev, ds, H * H * cin * 4))
                skip = ds
            else:
                skip = prev
            ad = add(f"s{stage}b{b}.add", Ho * Ho * cout)
            edges += [(c3, ad, Ho * Ho * cout * 4), (skip, ad, Ho * Ho * cout * 4)]
            prev, cin, H = ad, cout, Ho
    fc = add("fc", 2 * 2048 * 1000)
    edges.append((prev, fc, 2048 * 4))
    return "resnet50", nodes, edges


def evaluate(nodes, edges, side):
    c = np.array([f for _, f in nodes])
    traffic = sum(w for u, v, w in edges if side[u] != side[v])
    imb = abs(c[side == 0].sum() - c[side == 1].sum()) / c.sum()
    return traffic, imb


def solve_sb(nodes, edges, tol, budget_s, seed, device):
    import torch
    from ising_gpu import configs, solve
    from ising_gpu.graph import Graph

    n = len(nodes)
    c = np.array([f for _, f in nodes])
    c = c / c.sum()
    wmax = max(w for _, _, w in edges)
    Wt = np.zeros((n, n))
    for u, v, w in edges:
        Wt[u, v] += w / wmax
        Wt[v, u] += w / wmax
    best = (float("inf"), None, None)
    tried = []
    t0 = time.perf_counter()
    for lam in (0.5, 1, 2, 4, 8, 16, 32, 64, 128):
        Wp = 2 * lam * np.outer(c, c) - Wt / 2
        iu = np.triu_indices(n, 1)
        g = Graph(n=n, src=iu[0], dst=iu[1], w=Wp[iu].astype(np.float64), name="partition", sha1="model")
        res = solve(g, budget_s, seed, configs.get("sb_final"), device=device)
        side = (res["state"] > 0).astype(int)
        traffic, imb = evaluate(nodes, edges, side)
        tried.append({"lam": lam, "traffic_mb": traffic / 1e6, "imbalance": imb})
        if imb <= tol and traffic < best[0]:
            best = (traffic, side, lam)
    return best, tried, time.perf_counter() - t0


def solve_exact(nodes, edges, tol, time_limit):
    from ortools.sat.python import cp_model

    m = cp_model.CpModel()
    n = len(nodes)
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    scale = 1e-6
    c = [int(round(f * scale)) for _, f in nodes]
    tot = sum(c)
    load = sum(ci * xi for ci, xi in zip(c, x))
    m.Add(2 * load - tot <= int(tol * tot))
    m.Add(tot - 2 * load <= int(tol * tot))
    terms = []
    for u, v, w in edges:
        y = m.NewBoolVar("")
        m.Add(y >= x[u] - x[v])
        m.Add(y >= x[v] - x[u])
        terms.append(int(round(w / 1024)) * y)
    m.Minimize(sum(terms))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = 8
    t0 = time.perf_counter()
    st = s.Solve(m)
    dt = time.perf_counter() - t0
    side = np.array([s.Value(xi) for xi in x])
    return side, dt, s.StatusName(st)


def contiguous(nodes, edges, tol):
    c = np.array([f for _, f in nodes])
    best = (float("inf"), None)
    for k in range(1, len(nodes)):
        side = np.array([0] * k + [1] * (len(nodes) - k))
        t, imb = evaluate(nodes, edges, side)
        if imb <= tol and t < best[0]:
            best = (t, side)
    return best


def kernighan_lin(nodes, edges, tol, seeds=10):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for u, v, w in edges:
        G.add_edge(u, v, weight=G.get_edge_data(u, v, {"weight": 0})["weight"] + w)
    best = (float("inf"), None)
    for sd in range(seeds):
        a, b = nx.algorithms.community.kernighan_lin_bisection(G, weight="weight", seed=sd)
        side = np.array([0 if i in a else 1 for i in range(len(nodes))])
        t, imb = evaluate(nodes, edges, side)
        if imb <= tol and t < best[0]:
            best = (t, side)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--sb-budget", type=float, default=2.0, help="seconds per lambda")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--exact-limit", type=float, default=600)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    graphs = [transformer_graph(12, 128, 768, 3072, 12, "bert_base"),
              transformer_graph(12, 197, 768, 3072, 12, "vit_b16"), resnet50_graph()]
    out = {"description": __doc__.split("\n")[0], "label": "MODEL (traffic) / MEASURED (solve time)",
           "tolerance": args.tol, "date_utc": datetime.now(timezone.utc).isoformat(),
           "environment": {"python": platform.python_version(), "device": args.device}, "graphs": []}
    for name, nodes, edges in graphs:
        row = {"graph": name, "nodes": len(nodes), "edges": len(edges)}
        sbr = []
        for sd in range(args.seeds):
            (t, side, lam), tried, dt = solve_sb(nodes, edges, args.tol, args.sb_budget, sd, args.device)
            sbr.append({"seed": sd, "traffic_mb": t / 1e6 if side is not None else None, "lam": lam, "seconds": dt,
                        "sweep": tried})
        row["sb"] = sbr
        t, side = contiguous(nodes, edges, args.tol)
        row["contiguous_traffic_mb"] = t / 1e6
        t, side = kernighan_lin(nodes, edges, args.tol)
        row["kl_traffic_mb"] = t / 1e6 if side is not None else None
        side, dt, status = solve_exact(nodes, edges, args.tol, args.exact_limit)
        t, imb = evaluate(nodes, edges, side)
        row["exact"] = {"traffic_mb": t / 1e6, "imbalance": imb, "seconds": dt, "status": status}
        out["graphs"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "sb"}),
              [x["traffic_mb"] for x in sbr], [round(x["seconds"], 1) for x in sbr], flush=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
