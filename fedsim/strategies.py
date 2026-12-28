"""Client-selection + compression strategies on top of a delta-aggregation server."""
import numpy as np
import torch
import torch.nn.functional as F

# Candidate keep-ratios used by the deadline-aware scheduler.
GRID = [1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.001]


def topk_compress(tensors, keep_ratio):
    """Global top-k over the concatenated tensors; returns (sparse_like, residual)."""
    flat = torch.cat([t.reshape(-1) for t in tensors])
    k = max(1, int(round(keep_ratio * flat.numel())))
    k = min(k, flat.numel())
    _, idx = torch.topk(flat.abs(), k)
    mask = torch.zeros_like(flat)
    mask[idx] = 1.0
    sparse, start = [], 0
    for t in tensors:
        n = t.numel()
        sparse.append((t.reshape(-1) * mask[start:start + n]).reshape_as(t))
        start += n
    residual = [a - b for a, b in zip(tensors, sparse)]
    return sparse, residual


class BaseStrategy:
    """FedAvg-style dense delta aggregation (subclass to change selection/compression)."""

    name = "base"
    proximal = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.residuals = {}

    def select(self, sim, r):
        ids = sim.rng.choice(sim.active_ids, size=sim.per_round, replace=False)
        return [int(i) for i in ids], {}

    def transform_delta(self, sim, cid, delta, keep_ratio):
        return delta

    def aggregate(self, sim, updates):
        total = float(sum(u["weight"] for u in updates))
        new = [p.detach().clone() for p in sim.model.parameters()]
        for u in updates:
            w = u["weight"] / total
            for i, pl in enumerate(u["payload"]):
                new[i].add_(pl, alpha=w)
        sim.set_params(new)


class FedAvgStrategy(BaseStrategy):
    name = "fedavg"


class FedProxStrategy(BaseStrategy):
    name = "fedprox"
    proximal = True


class STCStrategy(BaseStrategy):
    """Random selection + top-k with client-side error feedback."""

    name = "stc"

    def select(self, sim, r):
        ids = sim.rng.choice(sim.active_ids, size=sim.per_round, replace=False)
        ids = [int(i) for i in ids]
        return ids, {i: float(sim.cfg.keep_ratio) for i in ids}

    def transform_delta(self, sim, cid, delta, keep_ratio):
        if keep_ratio >= 1.0:
            self.residuals.pop(cid, None)
            return delta
        res = self.residuals.get(cid)
        to_send = delta if res is None else [a + b for a, b in zip(delta, res)]
        sparse, residual = topk_compress(to_send, keep_ratio)
        self.residuals[cid] = residual
        return sparse


class POCStrategy(BaseStrategy):
    """Power-of-Choice: sample a candidate pool, keep the ones with HIGHEST local loss.

    Cho, Wang & Joshi (arXiv:2010.01243 / ICC 2019): the scheduler draws d >= k
    candidates, evaluates their local loss, and selects the k with the largest loss
    (larger loss = larger statistical utility).  NOTE: the starter skeleton sorted
    ascending (lowest loss), which is the opposite of the paper; fixed 2026-12-23.
    """

    name = "poc"

    def select(self, sim, r):
        k = max(int(self.cfg.poc_candidates), sim.per_round)
        pool = sim.rng.choice(sim.active_ids, size=min(k, len(sim.active_ids)), replace=False)
        pool = [int(c) for c in pool]
        losses = sim.client_losses(pool)
        pool.sort(key=lambda c: -losses.get(c, 0.0))
        chosen = pool[: sim.per_round]
        return chosen, {}


ABLATIONS = ("main", "fixed_q", "random_feasible")


class DeadlineStrategy(STCStrategy):
    """DeadlineFed: greedily rank clients by (loss_proxy * samples) / predicted time.

    - If time_budget > 0 it is treated as the per-round wall-clock budget: each client's
      keep-ratio is the largest grid ratio whose upload still fits inside the budget.
    - If time_budget <= 0 the configured keep_ratio is used for everyone (joint selection).

    v0.3 (B2, 2026-12-27; PROVISIONAL, spec pending GPT): additive mechanism ablations,
    selected by cfg.ablation (default "main"):
      * "main"            -- original behaviour, identical to the pre-v0.3 code path.
      * "fixed_q"         -- every client compresses at the same grid ratio cfg.ablation_q;
                             a client is feasible iff compute + downlink + upload(ablation_q)
                             fits the budget; the ranking score is unchanged.
      * "random_feasible" -- feasibility and per-client ratio exactly as in "main" (largest
                             feasible grid ratio), but the K clients are drawn uniformly at
                             random from the feasible set (own RNG, seed + 90210) instead of
                             by score.
    """

    name = "deadline"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ablation = str(getattr(cfg, "ablation", "main") or "main")
        if self.ablation not in ABLATIONS:
            raise ValueError(f"unknown deadline ablation: {self.ablation}; choose from {ABLATIONS}")
        self.ablation_q = float(getattr(cfg, "ablation_q", 0.25))
        if self.ablation == "fixed_q" and not any(abs(self.ablation_q - g) < 1e-12 for g in GRID):
            raise ValueError(f"ablation_q={self.ablation_q} is not a GRID value {GRID}")
        # dedicated generator for random_feasible (does not consume sim.rng or torch RNG)
        self.rng = np.random.default_rng(int(cfg.seed) + 90210)

    def select(self, sim, r):
        cids = [int(c) for c in sim.active_ids]
        losses = sim.client_losses(cids)
        B = self.cfg.time_budget
        dense = sim.dense_bytes
        scores, ratios = {}, {}
        for cid in cids:
            loss = losses.get(cid, 0.0)
            p = sim.profiles[cid]
            n = len(sim.client_indices[cid])
            ct = sim.compute_seconds_for(cid)
            down = sim.comm_seconds(dense, p.bw_down_mb)
            util = (loss + 1e-6) * n
            if B is not None and B > 0:
                allowed_up = B - ct - down
                if allowed_up <= 0:
                    continue
                if self.ablation == "fixed_q":
                    if (sim.comm_seconds(sim.compressed_bytes(self.ablation_q), p.bw_up_mb)
                            > allowed_up + 1e-9):
                        continue
                    ratio = self.ablation_q
                else:
                    # Feasibility must be checked on the *actual* top-k payload
                    # (8 bytes per kept coordinate), not on the raw keep ratio: at
                    # ratio 0.5 the payload equals the dense one, so a ratio-based
                    # check would over-admit clients and break the <= B guarantee.
                    feasible = [g for g in GRID
                                if sim.comm_seconds(sim.compressed_bytes(g), p.bw_up_mb)
                                <= allowed_up + 1e-9]
                    if not feasible:
                        continue
                    ratio = max(feasible)
            else:
                ratio = min(1.0, float(self.cfg.keep_ratio))
            up = sim.comm_seconds(sim.compressed_bytes(ratio), p.bw_up_mb)
            scores[cid] = util / (ct + down + up)
            ratios[cid] = ratio
        if not scores:
            # Defensive branch only: no client can finish within B even with the
            # smallest payload.  Return the globally fastest client at GRID[-1];
            # this branch does NOT guarantee <= B and is excluded from the A2
            # analysis (see assumption H5 in D2.1).
            self.last_info = {"feasible_n": 0, "fallback": 1}
            def t_full(c):
                return (sim.compute_seconds_for(c)
                        + sim.comm_seconds(dense, sim.profiles[c].bw_down_mb))
            cid = min(cids, key=t_full)
            return [cid], {cid: GRID[-1]}
        self.last_info = {"feasible_n": len(scores), "fallback": 0}
        if self.ablation == "random_feasible":
            cand = sorted(scores)
            k = min(sim.per_round, len(cand))
            pick = self.rng.choice(len(cand), size=k, replace=False)
            ranked = [cand[int(i)] for i in sorted(int(i) for i in pick)]
        else:
            ranked = sorted(scores, key=lambda c: -scores[c])[: sim.per_round]
        return [int(c) for c in ranked], {int(c): float(ratios[c]) for c in ranked}


class OortStrategy(BaseStrategy):
    """Oort-style guided participant selection (Lai et al., OSDI 2021), FedAvg aggregation, dense payloads.

    Added 2026-12-25 as an ADDITIVE baseline (the four original baselines and DeadlineFed are unchanged).

    Implementation of Oort Algorithm 1, adapted to this simulator (all deviations documented in
    the project's Oort implementation notes (2026-12-25)):
      * statistical utility  U(i) = |B_i| * sqrt( mean_k loss_k^2 ), where loss_k are per-sample
        cross-entropy values on the client's proxy samples (first `proxy_samples` local samples)
        under the round-start global model (our simulator's standard feedback surrogate; POC and
        DeadlineFed use the mean of the same proxy losses);
      * client duration t_i = deterministic client round duration with dense payload
        (compute + down + up), which is the simulator's observable system feedback;
      * pacer: preferred round duration T is a duration percentile (`round_threshold`, starts at the
        10th percentile, stepped by +-5 percentile points every W=20 rounds; 100 => T=inf).
        Rule follows the released Oort-derived selector (FedZero oort.py, stored in
        literature/fedzero_oort_ref.py): if |dU| <= 0.1 * U_prev over the last two windows -> relax
        (T up); if |dU| >= 5 * U_prev -> tighten (T down);
      * straggler penalty alpha = 2: utility *= (T/t_i)^2 when t_i > T;
      * exploitation: Util(i) = normalized clipped reward + sqrt(0.1*ln R / last_round) (temporal
        uncertainty bonus), times the straggler penalty; utility-weighted sampling without replacement
        among clients with Util >= 0.7 * min Util (the cutoff constant of the reference adapter);
      * exploration fraction starts at 0.9 and decays by 0.98 per round down to 0.2; unexplored
        clients are sampled by size (weighted, candidate pool = 5x) with the straggler penalty applied;
      * the outlier blacklist ("remove after >10 selections") is DISABLED, as in the reference adapter.
    """
    name = "oort"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = np.random.default_rng(int(cfg.seed) + 54321)
        self.started = False
        self.round = 0
        self.exploration = 0.9
        self.exploration_decay = 0.98
        self.exploration_min = 0.2
        self.round_threshold = 10.0
        self.pacer_step = 20
        self.pacer_delta = 5.0
        self.round_penalty = 2.0
        self.cut_off_factor = 0.7
        self.sample_window = 5.0
        self.clip_bound = 0.98
        self.arms = {}
        self.unexplored = set()
        self.explore_util_hist = []
        self.exploit_util_hist = []
        self.explore_clients = []
        self.exploit_clients = []
        self.success_clients = set()
        self._pending = {}
        self._dur = {}

    # ---------- helpers ----------
    def _duration(self, sim, cid):
        p = sim.profiles[cid]
        ct = sim.compute_seconds_for(cid)
        down = sim.comm_seconds(sim.dense_bytes, p.bw_down_mb)
        up = sim.comm_seconds(sim.dense_bytes, p.bw_up_mb)
        return ct + down + up

    def _init_arms(self, sim):
        for cid in sim.active_ids:
            cid = int(cid)
            d = self._duration(sim, cid)
            self._dur[cid] = d
            self.arms[cid] = {"reward": float(len(sim.client_indices[cid])),
                              "duration": d, "time_stamp": 0, "count": 0}
            self.unexplored.add(cid)
        self.started = True

    def _pacer(self, sim):
        R = self.round
        succ = self.success_clients

        def mean_util(lst):
            vals = [self.arms[c]["reward"] for c in lst if c in succ]
            return float(sum(vals)) / len(vals) if vals else 0.0

        self.explore_util_hist.append(mean_util(self.explore_clients))
        self.exploit_util_hist.append(mean_util(self.exploit_clients))
        self.success_clients = set()
        if R >= 2 * self.pacer_step and R % self.pacer_step == 0:
            last = sum(self.exploit_util_hist[-2 * self.pacer_step:-self.pacer_step])
            cur = sum(self.exploit_util_hist[-self.pacer_step:])
            if last > 0 and abs(cur - last) <= last * 0.1:
                self.round_threshold = min(100.0, self.round_threshold + self.pacer_delta)
            elif last > 0 and abs(cur - last) >= last * 5:
                self.round_threshold = max(self.pacer_delta, self.round_threshold - self.pacer_delta)
        durs = sorted(self._dur[c] for c in sim.active_ids)
        if self.round_threshold < 100.0:
            idx = min(int(len(durs) * self.round_threshold / 100.0), len(durs) - 1)
            return float(durs[idx])
        return float("inf")

    # ---------- strategy interface ----------
    def select(self, sim, r):
        if not self.started:
            self._init_arms(sim)
        self.round = int(r)
        K = sim.per_round
        active = [int(c) for c in sim.active_ids]
        explored = [c for c in active if self.arms[c]["count"] > 0]

        if len(explored) < K:
            # warm-up: fewer than K explored clients so far -> random feasible participants
            chosen = [int(c) for c in self.rng.choice(active, size=K, replace=False)]
            self.explore_clients, self.exploit_clients = list(chosen), []
        else:
            T = self._pacer(sim)
            scores = {}
            if explored:
                rewards = sorted(self.arms[c]["reward"] for c in explored)
                clip = rewards[min(int(len(rewards) * self.clip_bound), len(rewards) - 1)]
                mn, mx = rewards[0] * 0.999, rewards[-1]
                rg = max(mx - mn, 1e-4)
                for c in explored:
                    cr = min(self.arms[c]["reward"], clip)
                    ts = max(1, int(self.arms[c]["time_stamp"]))
                    sc = (cr - mn) / rg + np.sqrt(0.1 * np.log(self.round) / ts)
                    if self._dur[c] > T:
                        sc *= (T / self._dur[c]) ** self.round_penalty
                    scores[c] = abs(float(sc))
            # exploration (decay before use, as in the reference adapter)
            self.exploration = max(self.exploration * self.exploration_decay, self.exploration_min)
            explore_len = int(K * self.exploration)
            unexpl = [c for c in active if c in self.unexplored]
            explore_clients = []
            if unexpl and explore_len > 0:
                init = {}
                for c in unexpl:
                    r0 = float(len(sim.client_indices[c]))
                    if self._dur[c] > T:
                        r0 *= (T / self._dur[c]) ** self.round_penalty
                    init[c] = max(r0, 1e-9)
                cand = sorted(init, key=lambda c: -init[c])[: min(int(self.sample_window * explore_len), len(init))]
                explore_len = min(explore_len, len(cand))
                w = np.array([init[c] for c in cand], dtype=float)
                w /= w.sum()
                explore_clients = [int(x) for x in self.rng.choice(cand, size=explore_len, replace=False, p=w)]
            # exploitation
            exploit_clients = []
            exploit_len = min(K - len(explore_clients), len(scores))
            if exploit_len > 0 and scores:
                order = sorted(scores, key=lambda c: -scores[c])
                cutoff = scores[order[-1]] * self.cut_off_factor
                pool = []
                for c in order:
                    if scores[c] < cutoff and len(pool) > 10 * exploit_len:
                        break
                    pool.append(c)
                w = np.array([scores[c] for c in pool], dtype=float) + 1e-12
                w /= w.sum()
                exploit_clients = [int(x) for x in self.rng.choice(pool, size=exploit_len, replace=False, p=w)]
            chosen = explore_clients + exploit_clients
            if len(chosen) < K:
                rest = [c for c in active if c not in set(chosen)]
                if rest:
                    extra = self.rng.choice(rest, size=min(K - len(chosen), len(rest)), replace=False)
                    chosen += [int(x) for x in extra]
            self.explore_clients, self.exploit_clients = explore_clients, exploit_clients
            chosen = chosen[:K]

        # statistical-utility feedback for the participants (proxy loss, global model at round start)
        stats = sim.client_loss_stats(chosen)
        self._pending = {}
        for cid in chosen:
            _, mean_sq = stats[cid]
            self._pending[cid] = float(len(sim.client_indices[cid])) * float(np.sqrt(max(mean_sq, 0.0)))
        self.last_info = {}
        return chosen, {}

    def aggregate(self, sim, updates):
        super().aggregate(sim, updates)
        for u in updates:
            cid = int(u["cid"])
            if cid not in self._pending:
                continue
            arm = self.arms[cid]
            arm["reward"] = self._pending.pop(cid)
            arm["time_stamp"] = self.round
            arm["count"] += 1
            arm["duration"] = self._duration(sim, cid)
            self.unexplored.discard(cid)
            self.success_clients.add(cid)


STRATEGIES = {
    "fedavg": FedAvgStrategy,
    "fedprox": FedProxStrategy,
    "stc": STCStrategy,
    "poc": POCStrategy,
    "deadline": DeadlineStrategy,
    "oort": OortStrategy,
}


def make_strategy(name, cfg):
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy: {name}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[name](cfg)
