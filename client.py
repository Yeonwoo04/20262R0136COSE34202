#!/usr/bin/env python3
import argparse
import time

import requests
class Algorithm:
    POLICY = "model"
    USE_AR = False
    USE_FRESH = True
    USE_VOI = True
    SCALES = (1,)
    PRIOR_FORM = "pmf"         
    MAX_BID = 48
    K_SIZE = 64
    MAX_AGE = 17                
    PRIOR_STRENGTH = 300.0
    FRESH_STRENGTH = 3.0
    HAZARD_PRIOR_SCALE = 3.0
    HAZARD_SMOOTH = 5.0
    HAZARD_LR_RATIO = 3.0
    MEMORY = 96
    LEARNING_WEIGHT = 1.0
    PENALTY_PRIOR = 3.0
    EPSILON = 1e-4
    INITIAL_BID = 16
    STARTUP_GROWTH = 1.35
    STARTUP_MAX_ROUNDS = 20
    COMPLEXITY_PENALTY = 0.05
    PATTERN_FORGET = 0.995
    MIN_DETECT_SAMPLES = 4
    PATTERN_THRESHOLD = 0.9
    PATTERN_PATIENCE = 3
    AR_FORGET = 0.98
    AR_RIDGE = 1.0
    AR_CLIP = 0.95
    AR_SCORE_FORGET = 0.95
    SCORE_LR = 0.03
    FRESH_MIN_EVIDENCE = 40.0
    SWITCH_MARGIN = 0.5
    SWITCH_PATIENCE = 5
    SWITCH_COOLDOWN = 20
    LAMBDA_VOI = 1.0
    JITTER = (-1, 0, 0, 0, 1)

    KNOWS_TOTAL_ROUNDS = False
    PRIOR_SOURCE = "practice"    # "none": generalised start, prior bank built like a fresh bank
    KNOWN_PATTERN = None         # 1 or 2: specialised reference told the week (outside plan 40 section 2)
    VOI_FORM = "future"          # "future": g + lambda * informed future value; "gain": g + lambda * max(0, IG)
    DECISION = "greedy"          # "greedy" or "thompson" (sample pattern/state, then best bid for it)
    LAMBDA_RISK = 0.0            # uncertainty penalty lambda * SD[net | b]
    HAZARD_FORGET = 1.0          # per-result discount of hazard statistics (new idea)
    CHANGE_ALARM = False         # CUSUM response-shift alarm (plan 41 section 8 logic)
    CUSUM_DRIFT = 0.5
    CUSUM_THRESHOLD = 5.0
    SHIFT_ROUNDS = 5
    SHIFT_FAST_WEIGHT = 3.0
    SHIFT_TEMPER = 0.5
    BANK_MIX = False             # soft prior/fresh mixture instead of a hard switch (new idea)
    MIX_TEMPERATURE = 0.2
    FRESH_HAZARD = 0.2
    FRESH_HAZARD_WEIGHT = 1.0
    ADAPT_HAZARD = True
    ADAPT_SCALES = (1.0, 0.3, 0.1)
    ADAPT_FORGET = 0.995
    ADAPT_MARGIN = 2.0
    PARTICIPATION = True
    R_VALUES = (1.0, 1.2, 1.5, 2.0, 3.0, 6.0)
    R_INIT = (0.85, 0.06, 0.03, 0.02, 0.02, 0.02)
    R_EARLY_ROUNDS = 60
    R_JOIN_RATE = 0.03
    R_JOIN_LATE = 0.0005
    R_DROP_RATE = 0.002
    R_MIX_FLOOR = 0.01
    R_POST_FLOOR = 1e-6
    R_GATE = 0.95
    R_GATE_ROUNDS = 5
    R_GATE_HARD = True
    R_LEARN_GATE = 0.5           # >0: learn exactly like the fixed version while P(fewer senders) < this
    R_LIKE_PRIOR = True
    R_CENSORED_WEIGHT = 0.3
    R_ROBUST = 0.0               # share of a widened (box +-R_KERNEL) pmf in the r likelihood only
    R_KERNEL = 2
    FRESH_LOW_FRAC = 0.5         # uninformed LOW component support: k < frac * K_SIZE
    FRESH_HIGH_FRAC = 0.25       # uninformed HIGH component support: k >= frac * K_SIZE
    AIMD_ADD = 0.4
    AIMD_BETA = 0.85

    PRACTICE_W1 = ((14, 22), (15, 183), (16, 413), (17, 309), (18, 69), (19, 4))
    PRACTICE_LOW = ((0, 107), (1, 88), (2, 95), (3, 81), (4, 71), (5, 29), (6, 19), (7, 9), (8, 3))
    PRACTICE_HIGH = ((23, 1), (24, 1), (25, 3), (26, 15), (27, 31), (28, 66), (29, 82), (30, 103), (31, 72), (32, 64), (33, 38), (34, 15), (35, 7))
    PRACTICE_DUR_LOW = ((3, 24), (4, 12), (5, 14), (6, 15), (7, 15), (8, 14))
    PRACTICE_DUR_HIGH = ((3, 26), (4, 12), (5, 14), (6, 14), (7, 11), (8, 17))
    PRACTICE_STATS = None
    MS_HAZARD_SEGMENTS = 20.0
    MS_W_MAX = 400

    def __init__(self):
        import collections
        import random

        self.rng = random.Random()
        self._deque = collections.deque
        self.initial = None
        self.feedback_round = 0
        self.cached_round = None
        self.cached_bid = None
        self.last_prediction = None
        self.last_information_value = 0.0
        self.startup = True
        self.startup_bid = float(self.INITIAL_BID)
        self.window = float(self.INITIAL_BID)
        self.committed = None
        self.commit_streak = 0
        self.n_valid = 0
        self.unobserved = 0
        self.cusum = [0.0, 0.0]
        self.alarm_until = -1
        if self.POLICY == "aimd":
            return
        self.scale_prior = self._scale_priors() if self.PRIOR_SOURCE == "practice" else {}
        if self.PARTICIPATION:
            self._build_r_maps()
        self.banks = [self._new_bank("prior")]
        if self.USE_FRESH:
            self.banks.append(self._new_bank("fresh"))
        self.active = 0
        if self.KNOWN_PATTERN:
            self.committed = self.KNOWN_PATTERN
        self.switch_ewma = 0.0
        self.switch_streak = 0
        self.last_switch_round = -10 ** 9

    def _hist(self, pairs, divisor):
        out = [0.0] * self.K_SIZE
        total = float(sum(c for _, c in pairs))
        for value, count in pairs:
            out[min(self.K_SIZE - 1, int(value // divisor))] += count / total
        return out

    def _normal_pairs(self, mean, sd, lowest, highest, total=1.0):
        """Discretised normal as (value, weight) pairs; mass below `lowest` is lumped at `lowest`."""
        from statistics import NormalDist
        dist = NormalDist(mean, max(sd, 0.5))
        pairs = []
        for v in range(lowest, highest + 1):
            lo = float("-inf") if v == lowest else v - 0.5
            hi = float("inf") if v == highest else v + 0.5
            mass = (dist.cdf(hi) if hi != float("inf") else 1.0) - (dist.cdf(lo) if lo != float("-inf") else 0.0)
            if mass > 1e-12:
                pairs.append((v, total * mass))
        return pairs

    def _w_sources(self):
        if self.PRIOR_FORM == "normal":
            st = self.PRACTICE_STATS
            return [self._normal_pairs(*st[key], 0, self.MS_W_MAX) for key in ("w1", "low", "high")]
        return [self.PRACTICE_W1, self.PRACTICE_LOW, self.PRACTICE_HIGH]

    def _duration_sources(self):
        if self.PRIOR_FORM == "normal":
            st = self.PRACTICE_STATS
            return [self._normal_pairs(*st[key], 1, 4 * self.MAX_AGE, self.MS_HAZARD_SEGMENTS)
                    for key in ("dur_low", "dur_high")]
        return [self.PRACTICE_DUR_LOW, self.PRACTICE_DUR_HIGH]

    def _scale_priors(self):
        sources = self._w_sources()
        return {m: [self._hist(src, m) for src in sources] for m in self.SCALES}

    def _hazard_prior(self, durations):
        risk = [0.0] * self.MAX_AGE
        events = [0.0] * self.MAX_AGE
        for length, count in durations:
            weight = count * self.HAZARD_PRIOR_SCALE
            for age in range(min(length, self.MAX_AGE)):
                risk[age] += weight
            if length - 1 < self.MAX_AGE - 1:
                events[length - 1] += weight
        return risk, events

    def _new_bank(self, kind):
        width = self.MAX_BID + 1
        bank = {"kind": kind, "learn": [[0.0] * self.K_SIZE for _ in range(3)],
                "pen_c": [[self.PENALTY_PRIOR] * width for _ in range(3)],
                "pen_s": [[self.PENALTY_PRIOR * ((3 * l + 1) // 2) for l in range(width)] for _ in range(3)],
                "memory": self._deque(), "logodds": 0.0, "score": 0.0, "evidence": 0.0,
                "ar": [{"sxx": 0.0, "sxy": 0.0, "z": None, "z_round": -1, "on": 0.0, "off": 0.0} for _ in range(3)],
                "pending": None}
        if kind == "prior" and self.PRIOR_SOURCE == "practice":
            # Separate scale posteriors for pattern 1 and pattern 2 so one cannot contaminate the other.
            bank["scale_w"] = [{m: 1.0 / len(self.SCALES) for m in self.SCALES} for _ in (0, 1)]
            dur_low, dur_high = self._duration_sources()
            low = self._hazard_prior(dur_low)
            high = self._hazard_prior(dur_high)
            bank["risk"] = [low[0], high[0]]
            bank["events"] = [low[1], high[1]]
            if self.ADAPT_HAZARD:
                bank["hz_prior"] = ([low[0][:], high[0][:]], [low[1][:], high[1][:]])
                bank["hz_data"] = ([[0.0] * self.MAX_AGE for _ in (0, 1)], [[0.0] * self.MAX_AGE for _ in (0, 1)])
                bank["hz_score"] = [0.0] * len(self.ADAPT_SCALES)
                bank["hz_choice"] = 0
            self._refresh_prior_base(bank)
        else:
            uniform = [self.FRESH_STRENGTH / self.K_SIZE] * self.K_SIZE
            half = max(1, int(round(self.K_SIZE * self.FRESH_LOW_FRAC)))
            quarter = min(self.K_SIZE - 1, int(round(self.K_SIZE * self.FRESH_HIGH_FRAC)))
            low = [self.FRESH_STRENGTH / half if k < half else 0.0 for k in range(self.K_SIZE)]
            high = [self.FRESH_STRENGTH / (self.K_SIZE - quarter) if k >= quarter else 0.0 for k in range(self.K_SIZE)]
            bank["base"] = [uniform, low, high]
            # Weak hazard prior: mean segment about 5 rounds, worth one segment.
            bank["risk"] = [[self.FRESH_HAZARD_WEIGHT] * self.MAX_AGE for _ in (0, 1)]
            bank["events"] = [[self.FRESH_HAZARD * self.FRESH_HAZARD_WEIGHT] * self.MAX_AGE for _ in (0, 1)]
        total = sum(map(sum, bank["risk"]))
        bank["belief"] = [[r / total for r in row] for row in bank["risk"]]
        if self.PARTICIPATION:
            t = float(sum(self.R_INIT))
            bank["r_belief"] = [v / t for v in self.R_INIT]
            bank["r_pred"] = bank["r_belief"][:]
            bank["r_conf"] = False
            bank["r_streak"] = 0
        return bank

    def _build_r_maps(self):
        """For every r: u bin -> [(k bin, weight)] (stretch [u, u+1) to [r u, r(u+1))), the inverse
        k -> [(u, weight)], and tail[u][b] = share of the stretched u bin that lies at k >= b."""
        import math
        size = self.K_SIZE
        self.r_maps, self.r_inv, self.r_tail = [], [], []
        for r in self.R_VALUES:
            fwd = []
            for u in range(size):
                lo, hi = r * u, r * (u + 1)
                cells = []
                k = int(math.floor(lo))
                while k < hi and k < size - 1:
                    overlap = min(hi, k + 1) - max(lo, k)
                    if overlap > 1e-12:
                        cells.append((k, overlap / r))
                    k += 1
                rest = 1.0 - sum(w for _, w in cells)
                if rest > 1e-12:
                    cells.append((size - 1, rest))
                fwd.append(cells)
            inv = [[] for _ in range(size)]
            for u, cells in enumerate(fwd):
                for k, w in cells:
                    inv[k].append((u, w))
            tail = []
            for cells in fwd:
                row = [0.0] * (self.MAX_BID + 2)
                for b in range(self.MAX_BID + 2):
                    row[b] = sum(w for k, w in cells if k >= b)
                tail.append(row)
            self.r_maps.append(fwd)
            self.r_inv.append(inv)
            self.r_tail.append(tail)

    def _stretch(self, pmf, j):
        if j == 0 and self.R_VALUES[0] == 1.0:
            return pmf
        out = [0.0] * self.K_SIZE
        for u, pu in enumerate(pmf):
            if pu:
                for k, w in self.r_maps[j][u]:
                    out[k] += pu * w
        return out

    def _robust(self, pmf):
        """Heavier-tailed copy for judging r: one surprising k should not flip the participation belief."""
        if not self.R_ROBUST:
            return pmf
        width = self.R_KERNEL
        size = len(pmf)
        wide = [0.0] * size
        for k, v in enumerate(pmf):
            if v:
                lo, hi = max(0, k - width), min(size - 1, k + width)
                share = v / (hi - lo + 1)
                for i in range(lo, hi + 1):
                    wide[i] += share
        rho = self.R_ROBUST
        return [(1 - rho) * a + rho * b for a, b in zip(pmf, wide)]

    def _r_transition(self, belief, round_number):
        n = len(belief)
        join = self.R_JOIN_RATE if round_number <= self.R_EARLY_ROUNDS else self.R_JOIN_LATE
        out = [0.0] * n
        for j, pj in enumerate(belief):
            up = self.R_DROP_RATE if j < n - 1 else 0.0     
            down = join if j > 0 else 0.0                    
            out[j] += pj * (1 - up - down)
            if up:
                out[j + 1] += pj * up
            if down:
                out[j - 1] += pj * down
        return out

    def _mix_r(self, bank, pmfs_u):
        if self.R_GATE and not bank["r_conf"]:
            return pmfs_u      
        weights = [v if v >= self.R_MIX_FLOOR else 0.0 for v in bank["r_pred"]]
        if self.R_GATE and self.R_GATE_HARD:
            weights[0] = 0.0    
            if sum(weights) <= 0:
                weights = [0.0] + list(bank["r_pred"][1:])
        total = sum(weights)
        weights = [v / total for v in weights]
        if weights[0] == 1.0:
            return pmfs_u
        out = []
        for base_u, used_u in pmfs_u:
            mixed = []
            for vec in (base_u, used_u):
                acc = [0.0] * self.K_SIZE
                for j, wj in enumerate(weights):
                    if wj:
                        for k, v in enumerate(self._stretch(vec, j)):
                            acc[k] += wj * v
                mixed.append(acc)
            out.append((mixed[0], mixed[1]))
        return out

    def _refresh_prior_base(self, bank):
        base = [[0.0] * self.K_SIZE for _ in range(3)]
        for c in range(3):
            for m, w in bank["scale_w"][0 if c == 0 else 1].items():
                row = self.scale_prior[m][c]
                for k in range(self.K_SIZE):
                    base[c][k] += self.PRIOR_STRENGTH * w * row[k]
        bank["base"] = base

    def _transition(self, bank, belief):
        last = self.MAX_AGE - 1
        out = [[0.0] * self.MAX_AGE for _ in (0, 1)]
        for s in (0, 1):
            hz = bank["hazard"][s]
            for age, p in enumerate(belief[s]):
                if p:
                    out[s][min(age + 1, last)] += p * (1 - hz[age])
                    out[1 - s][0] += p * hz[age]
        return out

    def _prepare(self, bank, round_number):
        if bank["pending"] == round_number:
            return
        if "hz_prior" in bank:
            cands = []
            for scale in self.ADAPT_SCALES:
                hz_c = []
                for s in (0, 1):
                    risk = [a * scale + b for a, b in zip(bank["hz_prior"][0][s], bank["hz_data"][0][s])]
                    events = [a * scale + b for a, b in zip(bank["hz_prior"][1][s], bank["hz_data"][1][s])]
                    base = (sum(events) + 1) / (sum(risk) + 2)
                    hz_c.append([(e + self.HAZARD_SMOOTH * base) / (r + self.HAZARD_SMOOTH) for e, r in zip(events, risk)])
                cands.append(hz_c)
            bank["hz_cands"] = cands
            hazard = cands[bank["hz_choice"]]
        else:
            hazard = []
            for s in (0, 1):
                risk, events = bank["risk"][s], bank["events"][s]
                base = (sum(events) + 1) / (sum(risk) + 2)
                hazard.append([(e + self.HAZARD_SMOOTH * base) / (r + self.HAZARD_SMOOTH) for e, r in zip(events, risk)])
        bank["hazard"] = hazard
        previous = [row[:] for row in bank["belief"]]
        for _ in range(max(1, round_number - self.feedback_round) - 1):
            previous = self._transition(bank, previous)
        bank["old_belief"] = previous
        bank["predicted"] = self._transition(bank, previous)
        if self.PARTICIPATION:
            rb = bank["r_belief"]
            for step in range(max(1, round_number - self.feedback_round)):
                rb = self._r_transition(rb, self.feedback_round + 1 + step)
            bank["r_pred"] = rb
            bank["pmfs_u"] = self._component_pmfs(bank, round_number)
            bank["pmfs"] = self._mix_r(bank, bank["pmfs_u"])
        else:
            bank["pmfs"] = self._component_pmfs(bank, round_number)
        bank["pending"] = round_number

    @staticmethod
    def _normalize(row):
        total = sum(row)
        return [v / total for v in row]

    def _shift(self, pmf, delta):
        if abs(delta) < 1e-9:
            return pmf
        import math
        lo = math.floor(delta)
        frac = delta - lo
        size = len(pmf)
        out = [0.0] * size
        for k, p in enumerate(pmf):
            if p:
                a = min(size - 1, max(0, k + lo))
                b = min(size - 1, max(0, k + lo + 1))
                out[a] += p * (1 - frac)
                out[b] += p * frac
        return out

    @staticmethod
    def _moments(pmf):
        mean = sum(k * p for k, p in enumerate(pmf))
        var = sum(p * (k - mean) ** 2 for k, p in enumerate(pmf))
        return mean, max(1.0, var) ** 0.5

    def _component_pmfs(self, bank, round_number):
        """Base pmf and the pmf actually used for prediction (AR-adjusted) per component."""
        out = []
        for c in range(3):
            base = self._normalize([max(0.0, b + l) for b, l in zip(bank["base"][c], bank["learn"][c])])
            used = base
            if self.USE_AR:
                ar = bank["ar"][c]
                if ar["z"] is not None and ar["z_round"] == round_number - 1:
                    phi = max(-self.AR_CLIP, min(self.AR_CLIP, ar["sxy"] / (ar["sxx"] + self.AR_RIDGE)))
                    _, sd = self._moments(base)
                    shifted = self._shift(base, phi * ar["z"] * sd)
                    if c == 0:
                        cont = 1.0
                    else:
                        state = bank["predicted"][c - 1]
                        mass = sum(state)
                        cont = (mass - state[0]) / mass if mass > 0 else 0.0
                    import math
                    w_on = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, ar["off"] - ar["on"]))))
                    mix = w_on * cont
                    used = [u + mix * (s - u) for u, s in zip(base, shifted)]
            out.append((base, used))
        return out

    def _density_at(self, pmf, bid, loss):
        if loss == 0:
            value = sum(pmf[bid:])
        else:
            k = bid - loss
            value = pmf[k] if 0 <= k < len(pmf) else 0.0
        return (1 - self.EPSILON) * value + self.EPSILON / (bid + 1)

    def _pattern_weight(self, bank):
        import math
        if self.committed == 1:
            return 0.0
        if self.committed == 2:
            return 1.0
        x = max(-50.0, min(50.0, bank["logodds"]))
        return 1.0 / (1.0 + math.exp(-x))

    def _tables(self, bank, limit):
        """Loss densities, per-loss penalties and expected rewards for every component and bid."""
        densities, penalties, rewards = [], [], []
        floor_eps = self.EPSILON
        for c in range(3):
            pmf = bank["pmfs"][c][1]
            tail = [0.0] * (self.K_SIZE + 1)
            for k in range(self.K_SIZE - 1, -1, -1):
                tail[k] = tail[k + 1] + pmf[k]
            pen = [s / n for s, n in zip(bank["pen_s"][c], bank["pen_c"][c])]
            c_dens, c_rew = [None], [0.0]
            for bid in range(1, limit + 1):
                raw = [tail[bid]] + pmf[bid - 1::-1] if bid <= self.K_SIZE else [0.0] + pmf[::-1] + [0.0] * (bid - self.K_SIZE)
                floor = floor_eps / (bid + 1)
                dens = [(1 - floor_eps) * v + floor for v in raw[:bid + 1]]
                c_dens.append(dens)
                c_rew.append(sum(p * (bid - l - pen[l]) for l, p in enumerate(dens)))
            densities.append(c_dens)
            penalties.append(pen)
            rewards.append(c_rew)
        return densities, penalties, rewards

    @staticmethod
    def _upper_envelope(low_rewards, high_rewards):
        import bisect

        by_slope = {}
        for low, high in zip(low_rewards, high_rewards):
            slope = high - low
            by_slope[slope] = max(low, by_slope.get(slope, float("-inf")))
        lines, starts = [], []
        for slope, intercept in sorted(by_slope.items()):
            start = float("-inf")
            while lines:
                old_slope, old_intercept = lines[-1]
                start = (old_intercept - intercept) / (slope - old_slope)
                if start > starts[-1]:
                    break
                lines.pop()
                starts.pop()
            if not lines:
                start = float("-inf")
            lines.append((slope, intercept))
            starts.append(start)

        def evaluate(probability):
            index = bisect.bisect_right(starts, probability) - 1
            slope, intercept = lines[index]
            return slope * probability + intercept
        return evaluate

    def _select(self, bank, round_number, remaining):
        limit = min(self.MAX_BID, remaining)
        densities, penalties, rewards = self._tables(bank, self.MAX_BID)
        w2 = self._pattern_weight(bank)
        pred = bank["predicted"]
        high = sum(pred[1])
        hz = bank["hazard"]
        next_high_from_low = sum(p * h for p, h in zip(pred[0], hz[0]))
        next_high_from_high = sum(p * (1 - h) for p, h in zip(pred[1], hz[1]))
        next_high = next_high_from_low + next_high_from_high
        prefix_max1 = [float("-inf")]
        for b in range(1, self.MAX_BID + 1):
            prefix_max1.append(max(prefix_max1[-1], rewards[0][b]))
        envelopes = {}

        def future2(probability, future_remaining):
            lim = min(self.MAX_BID, future_remaining)
            if lim <= 0:
                return 0.0
            if lim not in envelopes:
                envelopes[lim] = self._upper_envelope(rewards[1][1:lim + 1], rewards[2][1:lim + 1])
            return envelopes[lim](probability)

        if self.DECISION == "thompson":
            if self.rng.random() < w2:
                c = 2 if self.rng.random() < high else 1
            else:
                c = 0
            best_bid = max(range(1, limit + 1), key=lambda b: rewards[c][b])
            self.last_information_value = 0.0
            bid = max(1, min(limit, best_bid + self.rng.choice(self.JITTER)))
            mix = [(1 - w2) * a + w2 * ((1 - high) * x + high * y)
                   for a, x, y in zip(densities[0][bid], densities[1][bid], densities[2][bid])]
            self.last_prediction = (sum(l * p for l, p in enumerate(mix)), 0.0)
            return bid
        # KNOWS_TOTAL_ROUNDS=False: no special last round (the TA: total rounds are not something a
        # congestion controller knows). True keeps the earlier behaviour (no exploration in round 1000).
        use_voi = self.USE_VOI and (not self.KNOWS_TOTAL_ROUNDS or round_number < 1000)
        best_bid, best_score, best_info = 1, float("-inf"), 0.0
        for bid in range(1, limit + 1):
            g1 = rewards[0][bid]
            g2 = (1 - high) * rewards[1][bid] + high * rewards[2][bid]
            score = (1 - w2) * g1 + w2 * g2
            if self.LAMBDA_RISK:
                second = (1 - w2) * sum(p * (bid - l - penalties[0][l]) ** 2 for l, p in enumerate(densities[0][bid]))
                second += w2 * sum(((1 - high) * a * (bid - l - penalties[1][l]) ** 2
                                    + high * b * (bid - l - penalties[2][l]) ** 2)
                                   for l, (a, b) in enumerate(zip(densities[1][bid], densities[2][bid])))
                score -= self.LAMBDA_RISK * max(0.0, second - score * score) ** 0.5
            info = 0.0
            if use_voi:
                future = uninformed = 0.0
                if w2 > 0:
                    d_low, d_high = densities[1][bid], densities[2][bid]
                    p_low, p_high = penalties[1], penalties[2]
                    for loss in range(bid + 1):
                        lo, hi = d_low[loss], d_high[loss]
                        prob = (1 - high) * lo + high * hi
                        if prob < 1e-12:
                            continue
                        posterior = min(1.0, max(0.0, (next_high_from_low * lo + next_high_from_high * hi) / prob))
                        exp_pen = ((1 - high) * lo * p_low[loss] + high * hi * p_high[loss]) / prob
                        rem = max(0, int(remaining - bid + loss + exp_pen))
                        future += prob * future2(posterior, rem)
                        uninformed += prob * future2(next_high, rem)
                if w2 < 1:
                    dens1 = densities[0][bid]
                    exp_loss = sum(l * p for l, p in enumerate(dens1))
                    exp_pen = sum(p * penalties[0][l] for l, p in enumerate(dens1))
                    rem1 = max(0, int(remaining - bid + exp_loss + exp_pen))
                    v1 = prefix_max1[min(self.MAX_BID, rem1)] if rem1 > 0 else 0.0
                else:
                    v1 = 0.0
                info = w2 * (future - uninformed)
                if self.VOI_FORM == "gain":
                    score += self.LAMBDA_VOI * max(0.0, info)
                else:
                    score += self.LAMBDA_VOI * (w2 * future + (1 - w2) * v1)
            if score > best_score + 1e-10:
                best_bid, best_score, best_info = bid, score, info
        self.last_information_value = best_info
        bid = max(1, min(limit, best_bid + self.rng.choice(self.JITTER)))
        exp_loss = (1 - w2) * sum(l * p for l, p in enumerate(densities[0][bid])) + w2 * sum(
            l * ((1 - high) * a + high * b) for l, (a, b) in enumerate(zip(densities[1][bid], densities[2][bid])))
        exp_pen = (1 - w2) * sum(p * penalties[0][l] for l, p in enumerate(densities[0][bid])) + w2 * sum(
            (1 - high) * a * penalties[1][l] + high * b * penalties[2][l]
            for l, (a, b) in enumerate(zip(densities[1][bid], densities[2][bid])))
        self.last_prediction = (exp_loss, exp_pen)
        return bid

    def _aimd_bid(self, remaining):
        value = self.startup_bid if self.startup else self.window
        value = max(1.0, min(float(self.MAX_BID), value))
        bid = int(value) + int(self.rng.random() < value % 1)
        return max(1, min(remaining, bid))

    def choose_bid(self, observation):
        round_number = int(observation["round"])
        player = observation["player"]
        remaining = int(player["remaining"])
        if self.initial is None:
            self.initial = int(player.get("initial", remaining))
        if remaining <= 0:
            return 0
        if self.cached_round == round_number:
            transmission_bid = self.cached_bid
        else:
            if self.committed == 1:
                s = 100000  # Total initial data.
                transmission_bid = int(self.initial / s * 100)
            elif self.POLICY == "aimd":
                transmission_bid = self._aimd_bid(remaining)
            elif self.startup and round_number <= self.STARTUP_MAX_ROUNDS:
                transmission_bid = max(1, min(remaining, self.MAX_BID, int(self.startup_bid)))
            else:
                self.startup = False
                bank = self.banks[self.active]
                self._prepare(bank, round_number)
                if self.BANK_MIX and len(self.banks) > 1 and self.banks[1]["evidence"] >= self.FRESH_MIN_EVIDENCE:
                    self._prepare(self.banks[1], round_number)
                    bank = self._mixed_bank()
                transmission_bid = self._select(bank, round_number, remaining)
            self.cached_round, self.cached_bid = round_number, transmission_bid

        transmission_bid = max(0, min(remaining, transmission_bid))
        return transmission_bid

    def _mixed_bank(self):
        """Virtual bank: prior and fresh predictions mixed by the recent score difference."""
        import math
        x = max(-50.0, min(50.0, self.switch_ewma / self.MIX_TEMPERATURE))
        wf = 1.0 / (1.0 + math.exp(-x))
        a, b = self.banks
        pmfs = []
        for c in range(3):
            used = [(1 - wf) * u + wf * v for u, v in zip(a["pmfs"][c][1], b["pmfs"][c][1])]
            pmfs.append((used, used))
        width = self.MAX_BID + 1
        pen_s = [[(1 - wf) * a["pen_s"][c][l] / a["pen_c"][c][l] + wf * b["pen_s"][c][l] / b["pen_c"][c][l]
                  for l in range(width)] for c in range(3)]

        def mix2(x, y):
            return [[(1 - wf) * u + wf * v for u, v in zip(r, q)] for r, q in zip(x, y)]
        return {"pmfs": pmfs, "pen_s": pen_s, "pen_c": [[1.0] * width for _ in range(3)],
                "predicted": mix2(a["predicted"], b["predicted"]), "hazard": mix2(a["hazard"], b["hazard"]),
                "logodds": (1 - wf) * a["logodds"] + wf * b["logodds"]}

    def _alarm_check(self, bank, round_number, bid, loss):
        """CUSUM on the standardised own-loss residual under the active bank's prediction."""
        pmfs = bank["pmfs"]
        pred = bank["predicted"]
        mass = [sum(pred[0]), sum(pred[1])]
        w2 = self._pattern_weight(bank)
        weights = (1 - w2, w2 * mass[0], w2 * mass[1])
        mix = [0.0] * (bid + 1)
        for c in range(3):
            pmf = pmfs[c][1]
            raw = [sum(pmf[bid:])] + pmf[bid - 1::-1]
            for l in range(bid + 1):
                mix[l] += weights[c] * raw[l]
        mean = sum(l * p for l, p in enumerate(mix))
        sd = max(1.0, sum(p * (l - mean) ** 2 for l, p in enumerate(mix)) ** 0.5)
        z = (loss - mean) / sd
        self.cusum[0] = max(0.0, self.cusum[0] + z - self.CUSUM_DRIFT)
        self.cusum[1] = max(0.0, self.cusum[1] - z - self.CUSUM_DRIFT)
        if max(self.cusum) > self.CUSUM_THRESHOLD and round_number > self.alarm_until:
            self.cusum = [0.0, 0.0]
            self.alarm_until = round_number + self.SHIFT_ROUNDS
            f = self.SHIFT_TEMPER
            for bk in self.banks:
                for c in range(3):
                    bk["learn"][c] = [v * f for v in bk["learn"][c]]
                    for l in range(self.MAX_BID + 1):
                        prior_c = self.PENALTY_PRIOR
                        prior_s = self.PENALTY_PRIOR * ((3 * l + 1) // 2)
                        bk["pen_c"][c][l] = prior_c + (bk["pen_c"][c][l] - prior_c) * f
                        bk["pen_s"][c][l] = prior_s + (bk["pen_s"][c][l] - prior_s) * f
                scaled = self._deque()
                for old_loss, old_pen, old_w, added in bk["memory"]:
                    new_added = [(c, start, [v * f for v in value] if isinstance(value, list) else value * f)
                                 for c, start, value in added]
                    scaled.append((old_loss, old_pen, [w * f for w in old_w], new_added))
                bk["memory"] = scaled
                bk["pending"] = None

    # ================================================================ learning
    def _learn_bank(self, bank, round_number, bid, loss, penalty):
        import math

        self._prepare(bank, round_number)
        if self.HAZARD_FORGET < 1.0:
            f = self.HAZARD_FORGET
            bank["risk"] = [[v * f for v in row] for row in bank["risk"]]
            bank["events"] = [[v * f for v in row] for row in bank["events"]]
        pmfs = bank["pmfs"]
        pred = bank["predicted"]
        mass = [sum(pred[0]), sum(pred[1])]
        used = [self._density_at(pmfs[c][1], bid, loss) for c in range(3)]
        p1 = used[0]
        p2 = mass[0] * used[1] + mass[1] * used[2]
        w2 = self._pattern_weight(bank)
        mix = (1 - w2) * p1 + w2 * p2
        bank["last_logscore"] = math.log(mix)
        bank["logodds"] = (self.PATTERN_FORGET * bank["logodds"] + math.log(p2) - math.log(p1)
                           - self.COMPLEXITY_PENALTY)
        r_comp = None
        if self.PARTICIPATION:
            pu = bank["pmfs_u"]
            if self.R_LIKE_PRIOR and bank["kind"] == "prior":
                ref = [self._normalize(bank["base"][c]) for c in range(3)]
            else:
                ref = [pu[c][1] for c in range(3)]
            r_dens = [[self._density_at(self._robust(self._stretch(ref[c], j)), bid, loss) for c in range(3)]
                      for j in range(len(self.R_VALUES))]
            gamma = self.R_CENSORED_WEIGHT if loss == 0 else 1.0
            joint = [bank["r_pred"][j] * ((1 - w2) * d[0] + w2 * (mass[0] * d[1] + mass[1] * d[2])) ** gamma
                     for j, d in enumerate(r_dens)]
            total = sum(joint)
            post = [max(self.R_POST_FLOOR, v / total) for v in joint]
            t2 = sum(post)
            bank["r_belief"] = [v / t2 for v in post]
            if self.R_GATE:
                p_up = 1.0 - bank["r_belief"][0]
                bank["r_streak"] = bank["r_streak"] + 1 if p_up >= self.R_GATE else 0
                if not bank["r_conf"] and bank["r_streak"] >= self.R_GATE_ROUNDS:
                    bank["r_conf"] = True
                elif bank["r_conf"] and p_up < 0.5:
                    bank["r_conf"] = False
                    bank["r_streak"] = 0
            r_comp = []
            for c in range(3):
                q = [bank["r_pred"][j] * r_dens[j][c] ** gamma for j in range(len(self.R_VALUES))]
                tq = sum(q)
                r_comp.append([v / tq for v in q])
            if self.R_LEARN_GATE and 1.0 - bank["r_belief"][0] < self.R_LEARN_GATE and not bank.get("r_conf"):
                r_comp = None    # not sure: learn in plain k units, exactly like the fixed version
        # State posterior and hazard learning (pattern-2 components).
        like = [used[1], used[2]]
        bank["belief"] = [[p * like[s] / p2 for p in pred[s]] for s in (0, 1)]
        if "hz_prior" in bank and w2 > 0.05:
            old_b = bank["old_belief"]
            total_old = sum(map(sum, old_b))
            for j, hz_c in enumerate(bank["hz_cands"]):
                pj = sum(old_b[s][a] * ((1 - hz_c[s][a]) * like[s] + hz_c[s][a] * like[1 - s])
                         for s in (0, 1) for a in range(self.MAX_AGE) if old_b[s][a])
                pj = max(1e-300, pj / max(1e-300, total_old))
                bank["hz_score"][j] = self.ADAPT_FORGET * bank["hz_score"][j] + w2 * math.log(pj)
            best = max(range(len(self.ADAPT_SCALES)), key=lambda j: bank["hz_score"][j])
            if bank["hz_score"][best] - bank["hz_score"][bank["hz_choice"]] > self.ADAPT_MARGIN:
                bank["hz_choice"] = best
        if max(like) / max(1e-15, min(like)) >= self.HAZARD_LR_RATIO:
            for s in (0, 1):
                hz = bank["hazard"][s]
                for age in range(self.MAX_AGE):
                    old = bank["old_belief"][s][age]
                    if not old:
                        continue
                    stay = old * (1 - hz[age]) * like[s] / p2
                    flip = old * hz[age] * like[1 - s] / p2
                    bank["risk"][s][age] += stay + flip
                    bank["events"][s][age] += flip
                    if "hz_data" in bank:
                        bank["hz_data"][0][s][age] += stay + flip
                        bank["hz_data"][1][s][age] += flip
        boost = self.SHIFT_FAST_WEIGHT if round_number <= self.alarm_until else 1.0
        weights = [boost * self.LEARNING_WEIGHT, boost * self.LEARNING_WEIGHT * sum(bank["belief"][0]),
                   boost * self.LEARNING_WEIGHT * sum(bank["belief"][1])]
        # AR residuals in k space and AR on/off scores.
        if self.USE_AR:
            for c in range(3):
                base = pmfs[c][0]
                ar = bank["ar"][c]
                if pmfs[c][1] is not base:
                    on = self._density_at(pmfs[c][1], bid, loss)
                    off = self._density_at(base, bid, loss)
                    ar["on"] = self.AR_SCORE_FORGET * ar["on"] + weights[c] * math.log(on)
                    ar["off"] = self.AR_SCORE_FORGET * ar["off"] + weights[c] * math.log(off)
                if weights[c] < 0.7 * self.LEARNING_WEIGHT:
                    ar["z"] = None
                    continue
                mean, sd = self._moments(base)
                if loss > 0:
                    k_obs = bid - loss
                else:
                    tail = base[bid:]
                    t = sum(tail)
                    k_obs = sum((bid + i) * p for i, p in enumerate(tail)) / t if t > 0 else bid
                z = (k_obs - mean) / sd
                if ar["z"] is not None and ar["z_round"] == round_number - 1:
                    ar["sxy"] = self.AR_FORGET * ar["sxy"] + ar["z"] * z
                    ar["sxx"] = self.AR_FORGET * ar["sxx"] + ar["z"] * ar["z"]
                ar["z"], ar["z_round"] = z, round_number
        added = []
        for c in (range(3) if r_comp is None else ()):
            w = weights[c]
            if loss > 0:
                k = bid - loss
                bank["learn"][c][k] += w
                added.append((c, k, w))
            else:
                total = [b + l for b, l in zip(bank["base"][c][bid:], bank["learn"][c][bid:])]
                t = sum(total)
                vector = [w * v / t for v in total] if t > 0 else [w / len(total)] * len(total)
                for i, v in enumerate(vector):
                    bank["learn"][c][bid + i] += v
                added.append((c, bid, vector))
            bank["pen_c"][c][loss] += w
            bank["pen_s"][c][loss] += w * penalty
        if r_comp is not None:
            for c in range(3):
                w = weights[c]
                total = [b + l for b, l in zip(bank["base"][c], bank["learn"][c])]
                vec = [0.0] * self.K_SIZE
                used_q = 0.0
                for j, q in enumerate(r_comp[c]):
                    if q < 1e-4:
                        continue
                    if loss > 0:
                        post = [0.0] * self.K_SIZE
                        for u, ov in self.r_inv[j][bid - loss]:
                            post[u] += ov * (max(0.0, total[u]) + 1e-9)
                    else:
                        tail = self.r_tail[j]
                        post = [max(0.0, total[u]) * tail[u][bid] for u in range(self.K_SIZE)]
                        if sum(post) <= 0:
                            post = [tail[u][bid] for u in range(self.K_SIZE)]
                    sp = sum(post)
                    if sp <= 0:
                        continue
                    for u in range(self.K_SIZE):
                        vec[u] += q * post[u] / sp
                    used_q += q
                if used_q <= 0:
                    continue
                vector = [w * v / used_q for v in vec]
                for u, v in enumerate(vector):
                    bank["learn"][c][u] += v
                added.append((c, 0, vector))
                bank["pen_c"][c][loss] += w
                bank["pen_s"][c][loss] += w * penalty
        bank["memory"].append((loss, penalty, weights, added))
        if len(bank["memory"]) > self.MEMORY:
            old_loss, old_pen, old_w, old_added = bank["memory"].popleft()
            for c, start, value in old_added:
                if isinstance(value, list):
                    for i, v in enumerate(value):
                        bank["learn"][c][start + i] -= v
                else:
                    bank["learn"][c][start] -= value
            for c in range(3):
                bank["pen_c"][c][old_loss] -= old_w[c]
                bank["pen_s"][c][old_loss] -= old_w[c] * old_pen
        # Prior bank: re-weight scale hypotheses with prior-only predictive densities.
        if bank["kind"] == "prior" and self.PRIOR_SOURCE == "practice" and len(self.SCALES) > 1:
            for m in self.SCALES:
                rows = self.scale_prior[m]
                bank["scale_w"][0][m] *= self._density_at(rows[0], bid, loss)
                bank["scale_w"][1][m] *= (mass[0] * self._density_at(rows[1], bid, loss)
                                          + mass[1] * self._density_at(rows[2], bid, loss))
            for weights in bank["scale_w"]:
                total = sum(weights.values())
                for m in self.SCALES:
                    weights[m] = max(1e-6, weights[m] / total)
                total = sum(weights.values())
                for m in self.SCALES:
                    weights[m] /= total
            self._refresh_prior_base(bank)
        bank["evidence"] += 1.0 if loss > 0 else 0.5
        bank["pending"] = None

    def _update_pattern_commit(self):
        if self.KNOWN_PATTERN:
            return
        bank = self.banks[self.active]
        import math
        x = max(-50.0, min(50.0, bank["logodds"]))
        p2 = 1.0 / (1.0 + math.exp(-x))
        if self.committed is not None:
            current = p2 if self.committed == 2 else 1 - p2
            if current < 0.5:
                self.committed = None
                self.commit_streak = 0
            return
        if self.n_valid < self.MIN_DETECT_SAMPLES:
            return
        leader = 2 if p2 >= 0.5 else 1
        confidence = max(p2, 1 - p2)
        if confidence >= self.PATTERN_THRESHOLD:
            self.commit_streak = self.commit_streak + 1 if getattr(self, "streak_leader", None) == leader else 1
            self.streak_leader = leader
            if self.commit_streak >= self.PATTERN_PATIENCE:
                self.committed = leader
        else:
            self.commit_streak = 0

    def _update_bank_switch(self, round_number):
        if len(self.banks) < 2:
            return
        prior, fresh = self.banks
        diff = fresh["last_logscore"] - prior["last_logscore"]
        self.switch_ewma = (1 - self.SCORE_LR) * self.switch_ewma + self.SCORE_LR * diff
        if self.BANK_MIX or round_number <= self.alarm_until:
            return
        target = 1 if self.switch_ewma >= self.SWITCH_MARGIN else 0 if self.switch_ewma <= -self.SWITCH_MARGIN else self.active
        if target != self.active and fresh["evidence"] >= self.FRESH_MIN_EVIDENCE:
            self.switch_streak += 1
            if self.switch_streak >= self.SWITCH_PATIENCE and round_number - self.last_switch_round >= self.SWITCH_COOLDOWN:
                self.active = target
                self.last_switch_round = round_number
                self.switch_streak = 0
        else:
            self.switch_streak = 0

    def on_result(self, result):
        if self.initial is None and "before" in result:
            self.initial = int(result["before"])
        round_number = int(result["round"])
        if round_number <= self.feedback_round:
            return
        bid, loss, penalty = (int(result[key]) for key in ("bid", "lost", "penalty"))
        delivered = bid - loss
        if bid > 0:
            self.unobserved = 0
            if self.startup:
                if loss == 0:
                    self.startup_bid = min(float(self.MAX_BID), self.startup_bid * self.STARTUP_GROWTH)
                else:
                    self.startup = False
                    self.window = float(max(1, delivered))
            elif self.POLICY == "aimd":
                if loss == 0 and delivered - penalty >= 0:
                    self.window += self.AIMD_ADD
                else:
                    self.window = max(1.0, self.window * self.AIMD_BETA)
        if self.POLICY != "aimd":
            if 0 < bid <= self.MAX_BID:
                self.n_valid += 1
                if self.CHANGE_ALARM:
                    active = self.banks[self.active]
                    self._prepare(active, round_number)
                    self._alarm_check(active, round_number, bid, loss)
                for bank in self.banks:
                    self._learn_bank(bank, round_number, bid, loss, penalty)
                self._update_bank_switch(round_number)
                self._update_pattern_commit()
            else:
                for bank in self.banks:
                    self._prepare(bank, round_number)
                    bank["belief"] = [row[:] for row in bank["predicted"]]
                    if self.PARTICIPATION:
                        bank["r_belief"] = bank["r_pred"][:]
                    bank["pending"] = None
            if round_number >= self.STARTUP_MAX_ROUNDS:
                self.startup = False
        self.feedback_round = round_number
        self.cached_round = None
                    

# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        from getpass import getpass
        password = getpass("Password: ")
        run(args.base_url, args.student_id, password, week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
