"""Rank intact experts with signed output interactions and an ending-position constraint.

At each budget boundary collect the Gram matrices again on the current
subnet's inputs. Replay earlier deletions with the new statistics. Removing
expert e costs G[e,e] + 2 * sum(G[e,j] for j already removed). Shared experts
never enter this objective. For ties, prefer the lower native expert ID.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np


def band_edges(budgets):
    """(128, 96), (96, 64), ... from an increasing budget list whose last entry is the full expert count."""
    b = sorted(int(x) for x in budgets)
    return tuple((b[i + 1], b[i]) for i in range(len(b) - 2, -1, -1))


def scatter_gram(B: np.ndarray, sel: np.ndarray, mask: np.ndarray, E: int) -> np.ndarray:
    """sum_{t in mask} scatter(B_t) -> [E, E] float64.  B: [N, k, k] per-token blocks on the k experts sel[t]."""
    idx = np.flatnonzero(mask)
    b = B[idx].astype(np.float64)
    sl = sel[idx].astype(np.int64)
    key = (sl[:, :, None] * E + sl[:, None, :]).reshape(-1)
    return np.bincount(key, weights=b.reshape(-1), minlength=E * E).reshape(E, E)


class DeletionState:
    """Cumulative costs for one routed layer."""

    def __init__(self, ga, gc, gr, na, nc, nr):
        self.ga, self.gc, self.gr = (np.asarray(x, np.float64) for x in (ga, gc, gr))
        self.na, self.nc, self.nr = float(na), float(nc), float(nr)
        n = len(self.ga)
        assert self.ga.shape == (n, n) == self.gc.shape == self.gr.shape
        self.alive = np.ones(n, bool)
        self.aa, self.ac, self.ar = np.zeros(n), np.zeros(n), np.zeros(n)
        self.da = self.dc = self.dr = 0.0
        self.deleted: list[int] = []
        self.fallback: list[bool] = []

    def marginals(self):
        costa = np.diag(self.ga) + 2.0 * self.aa
        costc = np.diag(self.gc) + 2.0 * self.ac
        costr = np.diag(self.gr) + 2.0 * self.ar
        rref = 1.0 - (self.dr + costr) / max(self.nr, 1e-12)
        rc = 1.0 - (self.dc + costc) / max(self.nc, 1e-12)
        feas = self.alive & (rc >= rref)
        return costa, costc, costr, rc, feas

    def delete(self, e0, costa, costc, costr, fallback):
        self.alive[e0] = False
        self.aa += self.ga[:, e0]
        self.ac += self.gc[:, e0]
        self.ar += self.gr[:, e0]
        self.da += costa[e0]
        self.dc += costc[e0]
        self.dr += costr[e0]
        self.deleted.append(int(e0))
        self.fallback.append(bool(fallback))


def choose(costa, rc, feas, alive):
    """Minimize cost under the floor, or maximize ending retention as a fallback."""
    if feas.any():
        cand = np.flatnonzero(feas)
        return int(cand[np.lexsort((cand, costa[cand]))[0]]), False
    return int(np.argmax(np.where(alive, rc, -np.inf))), True


def greedy(state: DeletionState, n_delete: int, log=None):
    for _ in range(n_delete):
        costa, costc, costr, rc, feas = state.marginals()
        e0, fb = choose(costa, rc, feas, state.alive)
        if log is not None:
            log.append(
                {
                    "e": e0,
                    "size_before": int(state.alive.sum()),
                    "cost": float(costa[e0]),
                    "fallback": fb,
                    "admissible": int(feas.sum()),
                }
            )
        state.delete(e0, costa, costc, costr, fb)


def state_for_band(ga, gc, gr, na, nc, nr, deleted, fallback):
    """Fresh state on the band's statistics with the earlier deletions replayed in order."""
    st = DeletionState(ga, gc, gr, na, nc, nr)
    for e, fb in zip(deleted, fallback):
        costa, costc, costr, _rc, _feas = st.marginals()
        st.delete(int(e), costa, costc, costr, bool(fb))
    return st


def band_step(stats, deleted, fallback, n_delete, log=None):
    """stats: dict(ga, gc, gr, na, nc, nr) of the band-start subnet.  Returns the extended state."""
    st = state_for_band(
        stats["ga"],
        stats["gc"],
        stats["gr"],
        stats["na"],
        stats["nc"],
        stats["nr"],
        deleted,
        fallback,
    )
    greedy(st, n_delete, log=log)
    return st


def finish_order(state: DeletionState):
    """Order the experts kept at every budget by continuing the greedy; returns the low-to-high deletion order."""
    while state.alive.sum() > 0:
        costa, costc, costr, rc, feas = state.marginals()
        e0, fb = choose(costa, rc, feas, state.alive)
        state.delete(e0, costa, costc, costr, fb)
    return list(state.deleted)


def fr_order_reference(ga, gc, na, nc, gr, nr):
    """Independent check of the first deletion band."""
    n = len(ga)
    alive = np.ones(n, bool)
    aa, ac, ar = np.zeros(n), np.zeros(n), np.zeros(n)
    da = dc = dr = 0.0
    out = []
    for _ in range(n):
        costa = np.diag(ga) + 2.0 * aa
        costc = np.diag(gc) + 2.0 * ac
        costr = np.diag(gr) + 2.0 * ar
        rr_ = 1.0 - (dr + costr) / max(float(nr), 1e-12)
        rc = 1.0 - (dc + costc) / max(float(nc), 1e-12)
        feasible = alive & (rc >= rr_)
        e0 = (
            int(np.argmin(np.where(feasible, costa, np.inf)))
            if feasible.any()
            else int(np.argmax(np.where(alive, rc, -np.inf)))
        )
        ar += gr[:, e0]
        dr += costr[e0]
        out.append(e0)
        alive[e0] = False
        aa += ga[:, e0]
        ac += gc[:, e0]
        da += costa[e0]
        dc += costc[e0]
    return out


def ranking_dict(
    orders_low_to_high: dict, budgets, topk: int, method: str, objective: str, provenance: dict
):
    """Standard ranking form: total_order_high_to_low per layer + nested keep sets per budget."""
    hi = {
        str(layer): [int(e) for e in orders_low_to_high[layer][::-1]]
        for layer in sorted(orders_low_to_high)
    }
    keep = {str(b): {layer: sorted(v[:b]) for layer, v in hi.items()} for b in budgets}
    std = hashlib.sha256(
        json.dumps(
            {"topk": topk, "keep_sets": keep}, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "kind": "expert_ranking",
        "layers": len(hi),
        "experts": len(next(iter(hi.values()))),
        "topk": topk,
        "budgets": list(budgets),
        "strictly_nested": True,
        "method": method,
        "objective": objective,
        "tie_break": "score, then lower original expert ID. Experts kept at every budget ordered by the same greedy continuation",
        "total_order_high_to_low": hi,
        "keep_sets": keep,
        "all_semantic_SHA256": std,
        "provenance": provenance,
    }


def validate_ranking(r: dict, layers: int, experts: int, budgets, topk: int = 8):
    """Legality: every layer is a permutation of 0..E-1, keep sets are the sorted prefixes (hence nested), sizes match
    the budgets, the smallest budget still has at least top-k experts.  Returns a dict of checks (all must be True)."""
    hi = r["total_order_high_to_low"]
    chk = {
        "layer_count": len(hi) == layers
        and sorted(int(layer) for layer in hi) == list(range(layers)),
        "permutations": all(sorted(v) == list(range(experts)) for v in hi.values()),
        "budgets": list(r["budgets"]) == list(budgets) and budgets[-1] == experts,
        "topk_fits": min(budgets) >= topk,
    }
    pref = True
    nested = True
    for layer, v in hi.items():
        prev = None
        for b in budgets:
            ks = r["keep_sets"][str(b)][layer]
            pref &= ks == sorted(v[:b]) and len(ks) == b
            if prev is not None:
                nested &= set(prev) <= set(ks)
            prev = ks
    chk["keep_sets_are_prefixes"] = bool(pref)
    chk["nested"] = bool(nested)
    chk["all_pass"] = all(chk.values())
    return chk
