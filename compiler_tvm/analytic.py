"""In-house analytic scheduler for CPU tensor contractions (engineering re-derivation of analytic blocking models: Low et al., TOMS 2016; Roller, OSDI 2022).

Template (same loop structure family as the MetaSchedule CPU multi-level tiling
rule, so the two methods search comparable spaces and share the TVM code generator):

    S0 (fused, parallel) | S1 | R0 | S2 | R1 | S3 (register tile; vector axis innermost)

with the accumulator cached at the S1 level (cache_write + reverse_compute_at) and
the reduction init decomposed at R0. Every spatial axis is split into 4 perfect
factors, every reduction axis into 2.

Instead of a learned cost model plus evolutionary search over thousands of measured
trials, the tile sizes are ranked by an analytical model of the machine:
  * register micro-kernel: cycles per reduction step = max(FMA issue, FMA latency
    chain, vector loads, broadcasts); accumulator spill and reload per micro-tile
    visit;
  * cache traffic: for each cache level, the outermost loop position whose
    working set fits defines the reuse point; traffic per tensor is footprint x
    reloads, where loops that do not index the tensor directly outside the reuse
    point do not reload it (stationarity), as in Timeloop/Orojenesis style
    analyses;
  * parallel balance: ceil(chunks / cores) waves.
Only the top-k model candidates are compiled and measured (k = 32 by default).
"""
from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, asdict


@dataclass
class Machine:
    name: str = "zen4"
    cores: int = 16
    freq_hz: float = 3.7e9
    lanes: int = 16  # fp32 lanes per vector register (AVX-512)
    vregs: int = 32
    fma_per_cycle: float = 1.0  # full-width vector FMAs per cycle (Zen 4: 2 x 256-bit)
    fma_latency: float = 4.0
    vload_per_cycle: float = 1.0  # full-width vector loads per cycle
    bcast_per_cycle: float = 2.0  # scalar broadcast loads per cycle
    store_per_cycle: float = 1.0
    l1_bytes: int = 32 * 1024
    l2_bytes: int = 1024 * 1024
    l3_bytes_per_core: int = 4 * 1024 * 1024
    l1_fill_bpc: float = 32.0  # sustained bytes per cycle into L1 (from L2)
    l2_fill_bpc: float = 16.0  # sustained bytes per cycle into L2 (from L3), all cores active
    l3_fill_bpc: float = 1.0  # per-core share of DRAM bandwidth (60 GB/s over 16 cores at 3.7 GHz)
    dram_bw: float = 60e9  # bytes/s for compulsory traffic
    fit_frac: float = 0.75  # usable fraction of a cache for one working set
    par_overhead_s: float = 4e-6  # fork-join of the parallel region
    microtile_overhead_cycles: float = 6.0

    def to_dict(self):
        return asdict(self)


MACHINES = {
    "zen4": Machine(),
    "spr": Machine(name="spr", fma_per_cycle=2.0, vload_per_cycle=2.0, bcast_per_cycle=2.0, l1_bytes=48 * 1024,
                   l2_bytes=2 * 1024 * 1024, l3_bytes_per_core=int(1.875 * 1024 * 1024), freq_hz=3.2e9),
}


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def factorizations(n, parts):
    """All ordered tuples of `parts` positive integers whose product is n."""
    if parts == 1:
        return [(n,)]
    out = []
    for d in divisors(n):
        for rest in factorizations(n // d, parts - 1):
            out.append((d,) + rest)
    return out


class Model:
    def __init__(self, spec: dict, machine: Machine, bytes_per=4):
        self.spec, self.m, self.bp = spec, machine, bytes_per
        self.saxes = list(spec["spatial"])
        self.raxes = list(spec["reduce"])
        self.vax = spec["vector_axis"]
        self.ext = {**spec["spatial"], **spec["reduce"]}
        # stride of the vector axis in each input: contiguous if it indexes only the last dim with coef 1
        self.vec_contig = {}
        for t, dims in spec["inputs"].items():
            uses = [d for d in dims if self.vax in d]
            if not uses:
                self.vec_contig[t] = None  # broadcast operand
            else:
                self.vec_contig[t] = (dims[-1] == {self.vax: 1}) and len(uses) == 1
        tensors = dict(spec["inputs"])
        self.tensors = tensors
        self.compulsory = sum(self._full_size(d) for d in tensors.values()) + self._full_size(spec["output"])

    def _full_size(self, dims):
        v = 1
        for d in dims:
            v *= sum(c * (self.ext[a] - 1) for a, c in d.items()) + 1
        return v * self.bp

    # --- candidate space -------------------------------------------------
    def axis_options(self):
        m = self.m
        opts = {}
        for a in self.saxes:
            fs = factorizations(self.ext[a], 4)
            if a == self.vax:
                # power-of-two register widths only: LLVM splits a <48 x float> vector badly
                # (measured 20x slower on the development task bert_qkvo, pilot 20261202-053655)
                fs = [f for f in fs if f[3] in (m.lanes, 2 * m.lanes, 4 * m.lanes)]
                if not fs:  # vector axis not a lane multiple (e.g. 197 tokens): scalar register tile
                    # (a whole-axis <197 x float> vector made LLVM compile for minutes per candidate,
                    # pilot 20261202-110358; v3 pads the axis instead)
                    fs = [f for f in factorizations(self.ext[a], 4) if f[3] == 1]
            else:
                fs = [f for f in fs if f[3] <= 14]
            opts[a] = fs
        for a in self.raxes:
            opts[a] = factorizations(self.ext[a], 2)
        return opts

    def regs_ok(self, cfg):
        m = self.m
        v = max(1, cfg[self.vax][3] // m.lanes)
        mr = 1
        for a in self.saxes:
            if a != self.vax:
                mr *= cfg[a][3]
        acc = mr * v
        return acc + v + 2 <= m.vregs and acc <= 28

    # --- model -----------------------------------------------------------
    def _loops(self, cfg):
        L = []
        for a in self.saxes:
            L.append((a, cfg[a][1], "S1"))
        for a in self.raxes:
            L.append((a, cfg[a][0], "R0"))
        for a in self.saxes:
            L.append((a, cfg[a][2], "S2"))
        for a in self.raxes:
            L.append((a, cfg[a][1], "R1"))
        for a in self.saxes:
            L.append((a, cfg[a][3], "S3"))
        return [x for x in L if x[1] > 1] or [L[-1]]

    def _footprint(self, dims, size):
        v = 1
        for d in dims:
            v *= sum(c * (size[a] - 1) for a, c in d.items()) + 1
        return v * self.bp

    def predict(self, cfg, detail=False):
        m = self.m
        L = self._loops(cfg)
        n = len(L)
        first_r0 = next((i for i, x in enumerate(L) if x[2] in ("R0", "S2", "R1", "S3")), n)
        # tile sizes inside each position p (loops L[p:])
        cur = {a: 1 for a in self.ext}
        sz = [None] * (n + 1)
        sz[n] = dict(cur)
        for p in range(n - 1, -1, -1):
            cur = dict(cur)
            cur[L[p][0]] *= L[p][1]
            sz[p] = cur

        def footprints(p):
            fp = {t: self._footprint(d, sz[p]) for t, d in self.tensors.items()}
            if p >= first_r0:
                fp["acc"] = self._footprint(self.spec["output"], sz[p])
            return fp

        def reloads(tensor_axes, p):
            r, seen = 1, False
            for q in range(p - 1, -1, -1):
                a, trip, _ = L[q]
                if a in tensor_axes:
                    seen = True
                if seen:
                    r *= trip
            return r

        taxes = {t: {a for d in dims for a in d} for t, dims in self.tensors.items()}

        def level_traffic(cap):
            for p in range(0, n + 1):
                fp = footprints(p)
                if sum(fp.values()) <= cap * m.fit_frac:
                    return sum(fp[t] * reloads(taxes[t], p) for t in self.tensors), p
            return float("inf"), n

        chunk_spatial = 1
        chunk_red = 1
        for a in self.saxes:
            chunk_spatial *= cfg[a][1] * cfg[a][2] * cfg[a][3]
        for a in self.raxes:
            chunk_red *= self.ext[a]
        v = max(1, cfg[self.vax][3] // m.lanes)
        mr = 1
        for a in self.saxes:
            if a != self.vax:
                mr *= cfg[a][3]
        acc = mr * v
        # loads per reduction step for each input
        vl, bc = 0.0, 0.0
        for t, dims in self.tensors.items():
            distinct = 1
            for a in self.saxes:
                if a != self.vax and a in taxes[t]:
                    distinct *= cfg[a][3]
            if self.vec_contig[t] is None:
                bc += distinct
            elif self.vec_contig[t]:
                vl += distinct * v
            else:  # strided vector operand: element-wise gather
                bc += distinct * v * m.lanes
        step = max(acc / m.fma_per_cycle, m.fma_latency, vl / m.vload_per_cycle, bc / m.bcast_per_cycle)
        steps = chunk_spatial * chunk_red / (mr * cfg[self.vax][3])
        r1 = 1
        for a in self.raxes:
            r1 *= cfg[a][1]
        visits = steps / r1
        compute = steps * step + visits * (2 * acc / m.store_per_cycle + m.microtile_overhead_cycles)
        t1, p1 = level_traffic(m.l1_bytes)
        t2, p2 = level_traffic(m.l2_bytes)
        out_bytes = chunk_spatial * self.bp
        mem = max(t1 / m.l1_fill_bpc, (t2 + out_bytes) / m.l2_fill_bpc)
        in_l3 = self.compulsory <= m.l3_bytes_per_core * m.cores
        t3 = 0.0
        if not in_l3:  # problem does not stay in the last-level cache: DRAM refills per chunk
            t3, p3 = level_traffic(m.l3_bytes_per_core)
            mem = max(mem, (t3 + out_bytes) / m.l3_fill_bpc)
        chunk_cycles = max(compute, mem) + 0.1 * min(compute, mem)  # imperfect overlap
        P = 1
        for a in self.saxes:
            P *= cfg[a][0]
        waves = math.ceil(P / m.cores)
        t = waves * chunk_cycles / m.freq_hz + m.par_overhead_s
        if not in_l3:
            t = max(t, self.compulsory / m.dram_bw)
        if detail:
            return {"pred_s": t, "compute_cycles": compute, "mem_cycles": mem, "l1_traffic": t1, "l2_traffic": t2,
                    "l3_traffic": t3, "acc_regs": acc, "parallel_chunks": P, "waves": waves, "step_cycles": step}
        return t

    # --- search ----------------------------------------------------------
    def search(self, k=24, samples=200000, climb=64, seed=0):
        """Return (ranked list of (pred, cfg), stats). Exhaustive if the space is small, else sampled + hill climb."""
        t0 = time.perf_counter()
        rng = random.Random(seed)
        opts = self.axis_options()
        axes = self.saxes + self.raxes
        size = 1
        for a in axes:
            size *= len(opts[a])
        seen = {}

        def key(cfg):
            return tuple(cfg[a] for a in axes)

        def consider(cfg):
            kk = key(cfg)
            if kk in seen:
                return seen[kk]
            if not self.regs_ok(cfg):
                seen[kk] = None
                return None
            p = self.predict(cfg)
            seen[kk] = p
            return p

        if size <= samples:
            for combo in itertools.product(*(opts[a] for a in axes)):
                consider(dict(zip(axes, combo)))
            mode = "exhaustive"
        else:
            for _ in range(samples):
                consider({a: rng.choice(opts[a]) for a in axes})
            mode = "sampled"
        # hill climb from the best sampled points: move one prime factor between two levels of one axis
        ranked = sorted(((p, kk) for kk, p in seen.items() if p is not None))[:climb]
        for p, kk in ranked:
            cfg = dict(zip(axes, kk))
            best_p = p
            improved = True
            while improved:
                improved = False
                for nb in self.neighbors(cfg):
                    q = consider(nb)
                    if q is not None and q < best_p * (1 - 1e-9):
                        best_p, cfg, improved = q, nb, True
                        break
        ranked = sorted(((p, kk) for kk, p in seen.items() if p is not None))
        out = []
        per_shape = {}
        for p, kk in ranked:
            cfg = dict(zip(axes, kk))
            shape = (cfg[self.vax][3],) + tuple(cfg[a][3] for a in self.saxes if a != self.vax)
            if per_shape.get(shape, 0) >= max(2, k // 6):
                continue  # keep the measured set diverse in register-tile shape
            per_shape[shape] = per_shape.get(shape, 0) + 1
            out.append((p, cfg))
            if len(out) >= k:
                break
        stats = {"space_size": size, "evaluated": len(seen), "mode": mode, "model_s": time.perf_counter() - t0}
        return out, stats

    def neighbors(self, cfg):
        res = []
        for a in self.saxes + self.raxes:
            f = list(cfg[a])
            for i in range(len(f)):
                for j in range(len(f)):
                    if i == j:
                        continue
                    for pr in (2, 3, 5, 7):
                        if f[i] % pr == 0:
                            g = list(f)
                            g[i] //= pr
                            g[j] *= pr
                            nb = dict(cfg)
                            nb[a] = tuple(g)
                            if a == self.vax and g[3] not in (self.m.lanes, 2 * self.m.lanes, 4 * self.m.lanes):
                                continue
                            if a in self.saxes and a != self.vax and g[3] > 14:
                                continue
                            res.append(nb)
        return res


def v3_plan(spec, kind, lanes=16):
    """v3 (written 2026-12-02 after the v1/v2 results; evaluated on held-out set 3):
    * shape padding (einsum tasks only): the vector axis is padded to a lane multiple and any
      other axis of extent > 16 without a divisor in [4, 14] (for example 197 tokens) to a
      multiple of 8, so register tiles exist for prime extents;
    * operand packing: an input whose vector-axis dimension is not innermost (attention
      scores QK^T with K stored [head, token, d]) is copied per parallel tile into a layout
      with that dimension innermost, so the vector loads become contiguous.
    Returns (padded_spec, pad_factor per axis or None, packed tensor names)."""
    import copy

    sp = copy.deepcopy(spec)
    factors = {}
    if kind in ("gemm", "bmm_nn", "bmm_nt"):
        for a, e in list(sp["spatial"].items()) + list(sp["reduce"].items()):
            f = 1
            if a == sp["vector_axis"] and e % lanes:
                f = lanes
            elif e > 16 and not any(e % d == 0 for d in range(4, 15)):
                f = 8
            factors[a] = f
            if f > 1:
                ne = -(-e // f) * f
                (sp["spatial"] if a in sp["spatial"] else sp["reduce"])[a] = ne
    packs = []
    for t, dims in sp["inputs"].items():
        uses = [i for i, d in enumerate(dims) if sp["vector_axis"] in d]
        if uses and uses[0] != len(dims) - 1 and len(dims[uses[0]]) == 1:
            packs.append(t)
            perm = [i for i in range(len(dims)) if i != uses[0]] + [uses[0]]
            sp["inputs"][t] = [dims[i] for i in perm]
    return sp, (factors if any(f > 1 for f in factors.values()) else None), packs


def _par_root(sch, b, lanes):
    """Parallelize (and vectorize when possible) a block left at the root."""
    loops = sch.get_loops(b)
    if len(loops) > 1:
        sch.parallel(sch.fuse(*loops[:-1]))
    else:
        sch.parallel(loops[0])
        return
    ext = sch.get(loops[-1]).extent
    if int(ext) % lanes == 0:
        _, inner = sch.split(loops[-1], factors=[None, lanes])
        sch.vectorize(inner)


def apply_schedule(func, spec, cfg, out_name="C", pad_name=None, lanes=16, version="v1", kind=None):
    """Apply the template with tile config `cfg` to the PrimFunc; returns the Schedule.

    v1 (frozen before the full batch): padding computed in its own parallel pass at the root.
    v2 (written after the v1 full-batch results; evaluated on new held-out tasks): the padding
    is computed inside each parallel tile (compute_at at the fused parallel loop, so the
    padded halo is produced next to its use and no extra fork-join pass is needed), and
    cfg["_unroll"] (0, 16 or 64) sets pragma_auto_unroll_max_step on the parallel loop.
    """
    from tvm import s_tir

    sch = s_tir.Schedule(func)
    v3_roots, v3_packs = [], []
    if version == "v3":
        spec_p, factors, packs = v3_plan(spec, kind, lanes)
        blk0 = sch.get_sblock(out_name)
        if factors:
            names0 = list(spec["spatial"]) + list(spec["reduce"])
            sch.pad_einsum(blk0, [factors[a] for a in names0])
            v3_roots += list(sch.get_producers(blk0)) + list(sch.get_consumers(blk0))
        for t in packs:
            reads = [r.source.name for r in sch.get(blk0).reads]
            idx = next(i for i, nm in enumerate(reads) if nm == t or nm.startswith(t + "_"))
            cb = sch.cache_read(blk0, idx, "global")
            dims = spec["inputs"][t]
            u = next(i for i, d in enumerate(dims) if spec["vector_axis"] in d)
            perm = [i for i in range(len(dims)) if i != u] + [u]
            if len(dims) == 3:
                sch.transform_layout(cb, ("write", 0), lambda x0, x1, x2: tuple((x0, x1, x2)[i] for i in perm))
            else:
                sch.transform_layout(cb, ("write", 0), lambda x0, x1: tuple((x0, x1)[i] for i in perm))
            v3_packs.append(cb)
        spec = spec_p
    saxes, raxes = list(spec["spatial"]), list(spec["reduce"])
    vax = spec["vector_axis"]
    pb = sch.get_sblock(pad_name) if pad_name is not None else None
    if pb is not None and version == "v1":  # v2 and v3 fuse the conv padding into the parallel tile
        h, w, c = sch.get_loops(pb)
        hw = sch.fuse(h, w)
        sch.parallel(hw)
        if c and spec["reduce"]["ci"] % lanes == 0:
            _, ci = sch.split(c, factors=[None, lanes])
            sch.vectorize(ci)
    blk = sch.get_sblock(out_name)
    loops = sch.get_loops(blk)
    names = saxes + raxes
    assert len(loops) == len(names), (len(loops), names)
    split = {}
    for a, lp in zip(names, loops):
        split[a] = sch.split(lp, factors=list(cfg[a]))
    order = [split[a][0] for a in saxes] + [split[a][1] for a in saxes] + [split[a][0] for a in raxes] +             [split[a][2] for a in saxes] + [split[a][1] for a in raxes] + [split[a][3] for a in saxes]
    sch.reorder(*order)
    par = sch.fuse(*[split[a][0] for a in saxes])
    sch.parallel(par)
    cw = sch.cache_write(blk, 0, "global")
    sch.reverse_compute_at(cw, split[saxes[-1]][1])
    sch.vectorize(split[vax][3])
    for a in saxes:
        if a != vax and cfg[a][3] > 1:
            sch.unroll(split[a][3])
    cl = sch.get_loops(cw)
    last = cl[-1]
    ext = cfg[vax][2] * cfg[vax][3]
    if ext % lanes == 0:
        _, inner = sch.split(last, factors=[None, lanes])
        sch.vectorize(inner)
    init = sch.decompose_reduction(blk, split[raxes[0]][0])
    sch.vectorize(sch.get_loops(init)[-1])
    if version in ("v2", "v3"):
        for cb in v3_packs:
            sch.compute_at(cb, par)
        for b in v3_roots:
            _par_root(sch, b, lanes)
        if pb is not None:
            sch.compute_at(pb, par)
            pl = sch.get_loops(pb)
            if spec["reduce"]["ci"] % lanes == 0:
                _, ci = sch.split(pl[-1], factors=[None, lanes])
                sch.vectorize(ci)
        u = int(cfg.get("_unroll", 0))
        if u:
            sch.annotate(par, "pragma_auto_unroll_max_step", u)
            sch.annotate(par, "pragma_unroll_explicit", 1)
    return sch
