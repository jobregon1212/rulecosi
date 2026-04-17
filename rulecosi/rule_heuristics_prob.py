"""
Probabilistic heuristics for RuleCOSI.

- RuleHeuristicsProb: your existing Beta-based lower-bound/mean (kept for backwards compatibility).
- RuleHeuristicsProbAtomic: NEW fast merge-time heuristics:
    * No popcount during merging (unless a candidate passes thresholds).
    * Uses atomic per-condition evidence (Naive Bayes-style) to compute class_dist/conf for merged rules.
    * Supports multiclass.
    * Still compatible with downstream sequential-covering because we can materialize cov_set bitmasks
      ONLY for candidates that survive thresholds.
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, Iterable, Optional

import numpy as np
from scipy.stats import beta as beta_dist

from .rule_heuristics import RuleHeuristics


# ---------------------------------------------------------------------
# NEW: Atomic / Naive-Bayes-style merging (fast) + multiclass
# ---------------------------------------------------------------------
class RuleHeuristicsProb(RuleHeuristics):
    """
    Fast merge-time heuristics:
    - Precompute per-condition log P(cond | y=k) once.
    - For a rule, store nb_evidence[k] = sum_{cond in A} log P(cond | y=k).
    - For merged rule (union of conditions), combine evidence additively and compute posterior via softmax.
    - Avoid popcount during merge evaluation:
        * Use an approximate cov_count (independence on parent coverages) for thresholding.
        * Only if a candidate survives thresholds, materialize cov_set via bitset AND (NO popcount).
    - Supports multiclass.
    - Optional leaf-informed Dirichlet smoothing for “class_dist” when recomputing from counts (pruning stage).
      (This is NOT “calibration”; it’s just conjugate smoothing.)
    """

    def __init__(self, *args,
                 nb_alpha: float = 1.0,
                 eps: float = 1e-12,
                 tau: float = 0.0,
                 tau_max: float = 0.0,
                 mix_n0: float = 50.0,
                 mix_weight: str = "rational",
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_alpha = float(nb_alpha)
        self.eps = float(eps)
        self.tau = float(tau)
        self.tau_max = float(tau_max)
        self.mix_n0 = float(mix_n0)
        self.mix_weight = str(mix_weight)

        self._log_prior: Optional[np.ndarray] = None                    # shape (K,)
        self._log_p_cond_given_y: Dict[int, np.ndarray] = {}            # cond_id -> (K,)
        self._class_counts: Optional[np.ndarray] = None                 # shape (K,)
        self._N: Optional[int] = None

        self.fast_pessimistic_error = True #bool(kwargs.pop("fast_pessimistic_error", True))
        self._log_p_cond = {}  # cond_id -> log P(cond=1)



    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        expz = np.exp(z)
        s = np.sum(expz)
        if s <= 0:
            # fallback uniform
            return np.ones_like(expz) / expz.size
        return expz / s

    def _mix_lambda(self, cov_count: float) -> float:
        """
        Weight for NB posterior in the hybrid:
          post = lam * post_nb + (1-lam) * post_smooth

        lam increases with cov_count, so small-support rules rely more on smoothing.
        """
        n0 = float(self.mix_n0)
        if n0 <= 0:
            return 1.0  # pure NB

        if self.mix_weight == "exp":
            lam = 1.0 - math.exp(-cov_count / max(n0, self.eps))
        else:
            # default: "rational"
            lam = cov_count / (cov_count + n0)

        # clamp
        if lam < 0.0:
            lam = 0.0
        elif lam > 1.0:
            lam = 1.0
        return float(lam)

    def initialize_sets(self, float_feats=None, cat_feats=None):
        super().initialize_sets()
        self._init_nb_tables()

    def _init_nb_tables(self):
        """
        Build:
        - log_prior[k]
        - log_p_cond_given_y[cond_id][k] = log( (count(cond & y=k) + alpha) / (count(y=k) + 2*alpha) )
        We only model P(cond=1 | y), since rule antecedents are presence constraints.
        """
        K = self.n_classes
        N = self.X.shape[0]
        self._N = int(N)

        # class counts
        class_counts = np.zeros(K, dtype=float)
        for k in range(K):
            class_counts[k] = float(self.bitarray_.get_number_ones(self.training_bit_sets[k]))
        self._class_counts = class_counts

        # symmetric Dirichlet prior for class prior
        alpha0 = self.nb_alpha
        prior = (class_counts + alpha0) / (class_counts.sum() + K * alpha0)
        prior = np.clip(prior, self.eps, 1.0)
        self._log_prior = np.log(prior)

        # per-condition tables
        self._log_p_cond_given_y = {}

        self._log_p_cond = {}
        for cond_id in self.condition_map.keys():
            arr = np.zeros(K, dtype=float)
            n_cond_total = 0.0

            for k in range(K):
                n_y = class_counts[k]
                n_cond_y = float(self.bitarray_.get_number_ones(self._cond_cov_dict[k][cond_id]))
                n_cond_total += n_cond_y

                p = (n_cond_y + self.nb_alpha) / (n_y + 2.0 * self.nb_alpha)
                p = min(max(p, self.eps), 1.0)
                arr[k] = math.log(p)

            self._log_p_cond_given_y[int(cond_id)] = arr

            # marginal P(cond=1) with the SAME smoothing idea (avoids log(0))
            p_marg = (n_cond_total + self.nb_alpha) / (N + 2.0 * self.nb_alpha)
            p_marg = min(max(p_marg, self.eps), 1.0)
            self._log_p_cond[int(cond_id)] = math.log(p_marg)


        # for cond_id in self.condition_map.keys():
        #     arr = np.zeros(K, dtype=float)
        #     for k in range(K):
        #         n_y = class_counts[k]
        #         n_cond_y = float(self.bitarray_.get_number_ones(self._cond_cov_dict[k][cond_id]))
        #         p = (n_cond_y + self.nb_alpha) / (n_y + 2.0 * self.nb_alpha)
        #         p = min(max(p, self.eps), 1.0)
        #         arr[k] = math.log(p)
        #     self._log_p_cond_given_y[int(cond_id)] = arr

    def _get_log_p_cond_given_y(self, cond_id: int) -> np.ndarray:
        cond_id = int(cond_id)
        v = self._log_p_cond_given_y.get(cond_id, None)
        if v is not None:
            return v

        K = self.n_classes
        if self._class_counts is None:
            # safety fallback
            self._class_counts = np.zeros(K, dtype=float)
            for k in range(K):
                self._class_counts[k] = float(self.bitarray_.get_number_ones(self.training_bit_sets[k]))

        arr = np.zeros(K, dtype=float)
        for k in range(K):
            n_y = float(self._class_counts[k])
            n_cond_y = float(self.bitarray_.get_number_ones(self._cond_cov_dict[k][cond_id]))
            p = (n_cond_y + self.nb_alpha) / (n_y + 2.0 * self.nb_alpha)
            p = min(max(p, self.eps), 1.0)
            arr[k] = math.log(p)

        self._log_p_cond_given_y[cond_id] = arr
        return arr

    def _sum_log_p_cond_given_y(self, cond_ids: Iterable[int]) -> np.ndarray:
        K = self.n_classes
        s = np.zeros(K, dtype=float)
        for cid in cond_ids:
            s += self._get_log_p_cond_given_y(int(cid))
        return s

    def estimate_conditions_heuristics(self, conditions, not_cov_mask=None, rule=None):
        """
        FAST approximate heuristics for inner loops:
        - No bitset AND
        - No popcount
        - Uses:
            * NB posterior for class distribution
            * independence product of marginal P(cond) for cov_count
        Returns a dict with at least:
            cov_count, class_cov_count
        """
        K = self.n_classes
        N = float(self._N if self._N is not None else self.X.shape[0])

        # conditions are tuples like (cond_id, Condition)
        cond_ids = [int(c[0]) if not isinstance(c, int) else int(c) for c in conditions]

        if len(cond_ids) == 0:
            # not typically needed for your simplify loop (handled upstream),
            # but keep something safe.
            d = self.create_empty_heuristics_dict()
            d["cov_count"] = N if not_cov_mask is None else float(np.sum(not_cov_mask))
            # fallback to prior
            post = np.exp(self._log_prior - np.max(self._log_prior))
            post = post / max(np.sum(post), self.eps)
            d["class_cov_count"] = (post * d["cov_count"]).tolist()
            d["class_dist"] = post.tolist()
            # d["conf"] = d["class_dist"]
            d["conf"] = post.tolist()
            return d

        # NB posterior (same as you already do)
        evidence = self._sum_log_p_cond_given_y(cond_ids)
        logits = self._log_prior + evidence
        post = self._softmax(logits)

        # approximate coverage probability via independence on marginals
        log_cov = 0.0
        for cid in cond_ids:
            log_cov += self._log_p_cond.get(cid, math.log(self.eps))

        cov_prob = math.exp(log_cov)
        cov_count = cov_prob * N

        # if pruning mask is provided, scale by remaining fraction (cheap)
        if not_cov_mask is not None:
            rem = float(np.sum(not_cov_mask))
            cov_count *= (rem / max(N, 1.0))

        d = self.create_empty_heuristics_dict()
        d["cov_count"] = float(cov_count)
        d["class_cov_count"] = (post * cov_count).tolist()
        d["class_dist"] = post.tolist()
        # d["conf"] = d["class_dist"]
        # conf[k] approximated by posterior P(y=k|A)
        d["conf"] = post.tolist()
        d["conf_lb"] = None
        return d


    def _leaf_informed_posterior_mean(self, counts: np.ndarray, rule) -> np.ndarray:
        """
        Dirichlet posterior mean with prior from rule.local_class_dist, strength tau.
        If no local prior is available, uses symmetric prior.
        """
        K = self.n_classes
        counts = counts.astype(float)
        cov_count = float(counts.sum())

        if self.tau <= 0:
            # no smoothing
            if cov_count <= 0:
                return np.ones(K) / K
            return counts / cov_count

        # tau_eff: optionally cap and/or scale by cov_count
        tau_eff = self.tau
        if self.tau_max and self.tau_max > 0:
            tau_eff = min(tau_eff, self.tau_max)
        tau_eff = min(tau_eff, cov_count)

        if rule is not None and getattr(rule, "local_class_dist", None) is not None:
            prior_p = np.array(rule.local_class_dist, dtype=float).reshape((K,))
            prior_p = prior_p / max(prior_p.sum(), self.eps)
        else:
            prior_p = np.ones(K, dtype=float) / K

        alpha = tau_eff * prior_p + self.eps
        post = counts + alpha
        post = post / max(post.sum(), self.eps)
        return post

    def get_conditions_heuristics(self, conditions,not_cov_mask=None, rule=None):
        """
        Exact cov_set + counts (once per rule when recompute=True is used), but class_dist/conf
        are computed using atomic NB posterior OR leaf-informed Dirichlet smoothing on counts
        (depending on whether rule is available).
        """
        d,not_cov_mask = super().get_conditions_heuristics(conditions,not_cov_mask=not_cov_mask)

        cond_ids = frozenset([int(c[0]) for c in conditions])
        d["cond_ids"] = cond_ids

        # store NB evidence so merge can be O(K) + O(|overlap|)
        evidence = self._sum_log_p_cond_given_y(cond_ids)
        d["nb_evidence"] = evidence

        if d["cov_count"] == 0:
            d["class_dist"] = None
            d["conf_lb"] = None
            return d, not_cov_mask

        # Build posterior distribution for this rule:
        # Option A: pure NB posterior from atomic evidence (recommended for your “atomic merge” idea)
        logits = self._log_prior + evidence
        post_nb = self._softmax(logits)

        counts = np.array(d["class_cov_count"], dtype=float)
        post_smooth = self._leaf_informed_posterior_mean(counts, rule=rule)

        # Hybrid: NB for large-support rules, smoothing for small-support rules
        cov_count = float(d.get("cov_count", float(counts.sum())))
        lam = self._mix_lambda(cov_count)

        post = lam * post_nb + (1.0 - lam) * post_smooth

        # numeric safety + renormalize
        post = np.clip(post, self.eps, 1.0)
        post = post / max(post.sum(), self.eps)

        # (optional) keep for debugging/ablation logs
        d["prob_mix_lambda"] = lam

        d["class_dist"] = post.tolist()
       # d["conf"] = d["class_dist"]
        d["conf_lb"] = None
        return d, not_cov_mask

    def compute_rule_heuristics(self, ruleset, not_cov_mask=None,
                                sequential_covering=False, recompute=False):
        """Override to pass the Rule object into get_conditions_heuristics during recomputation.

        This ensures leaf-informed smoothing / priors (when enabled) can be used in the pruning stage
        without changing the default behavior for other paths.
        """
        if recompute:
            for rule in ruleset:
                heuristics_dict, _ = self.get_conditions_heuristics(rule.A, rule=rule)
                rule.set_heuristics(heuristics_dict)
            return
        return super().compute_rule_heuristics(
            ruleset,
            not_cov_mask=not_cov_mask,
            sequential_covering=sequential_covering,
            recompute=recompute,
        )


    def combine_heuristics(self, heuristics_dict1, heuristics_dict2,
                          cov_threshold: Optional[float] = None,
                          conf_threshold: Optional[float] = None):
        """
        Fast merge-time combine:
        - Compute union cond_ids and NB posterior without popcount.
        - Approximate coverage using parent cov_counts (independence assumption).
        - Early reject using thresholds BEFORE any bitset AND.
        - If survives, materialize cov_set via AND (still NO popcount).
        """
        K = self.n_classes
        N = float(self._N if self._N is not None else self.X.shape[0])

        cids1: FrozenSet[int] = heuristics_dict1.get("cond_ids", frozenset())
        cids2: FrozenSet[int] = heuristics_dict2.get("cond_ids", frozenset())
        union_ids = cids1 | cids2
        inter_ids = cids1 & cids2

        # Combine evidence
        e1 = heuristics_dict1.get("nb_evidence", np.zeros(K))
        e2 = heuristics_dict2.get("nb_evidence", np.zeros(K))
        if len(inter_ids) > 0:
            e_inter = self._sum_log_p_cond_given_y(inter_ids)
        else:
            e_inter = 0.0
        evidence = e1 + e2 - e_inter

        logits = self._log_prior + evidence
        post = self._softmax(logits)
        conf_max = float(np.max(post))

        # Approx coverage: (cov1 * cov2) / N (independence on parent rules)
        # Approx coverage (kept for cheap "cov" metadata), but DO NOT use it for early rejection:
        # (cov1 * cov2) / N assumes independence and can severely under-estimate overlap for correlated conditions.
        n1 = float(heuristics_dict1.get("cov_count", 0.0))
        n2 = float(heuristics_dict2.get("cov_count", 0.0))
        cov_count_approx = (n1 * n2) / max(N, 1.0)
        cov_approx = cov_count_approx / max(N, 1.0)

        # Early reject (no bitset operations)

       # Use an upper bound on overlap coverage: overlap_count <= min(n1, n2)
       # So overlap_coverage <= min(n1, n2) / N
        cov_upper = min(n1, n2) / max(N, 1.0)
        # if cov_threshold is not None and cov_approx < float(cov_threshold):
        if cov_threshold is not None and cov_upper < float(cov_threshold):
            d = self.create_empty_heuristics_dict()
            d["cond_ids"] = union_ids
            d["nb_evidence"] = evidence
            d["class_dist"] = None
            d["conf_lb"] = None
            return d

        if conf_threshold is not None and conf_max < float(conf_threshold):
            d = self.create_empty_heuristics_dict()
            d["cond_ids"] = union_ids
            d["nb_evidence"] = evidence
            d["class_dist"] = None
            d["conf_lb"] = None
            return d

        # Survived thresholds => now materialize cov_set (still no popcount)
        # We DO popcount for survivors only. This keeps speed (few survivors) while aligning with RC+ behavior.
        cov_set1 = heuristics_dict1.get("cov_set", None)
        cov_set2 = heuristics_dict2.get("cov_set", None)
        cov_set = None
        if cov_set1 is not None and cov_set2 is not None:
            cov_set = [None for _ in range(K + 1)]
            for i in range(K + 1):
                cov_set[i] = cov_set1[i] & cov_set2[i]

        # Build heuristics dict. Prefer exact popcounts when cov_set exists.
        d = self.create_empty_heuristics_dict()
        d["cond_ids"] = union_ids
        d["nb_evidence"] = evidence
        d["cov_set"] = cov_set

        # # approximate counts
        # class_cov = (post * cov_count_approx).tolist()
        # d["class_cov_count"] = class_cov
        # d["cov_count"] = float(cov_count_approx)
        # d["cov"] = float(cov_approx)
        #
        # # support approx
        # d["supp"] = (np.array(class_cov, dtype=float) / max(N, 1.0)).tolist()
        #
        # # confidence distribution
        # d["class_dist"] = post.tolist()
        # d["conf"] = d["class_dist"]

        if cov_set is not None:
            cov_count = float(self.bitarray_.get_number_ones(cov_set[-1]))
            if cov_count <= 0:
                d["class_dist"] = None
                d["conf_lb"] = None
                return d

            class_cov_count = [float(self.bitarray_.get_number_ones(cov_set[i])) for i in range(K)]
            d["cov_count"] = cov_count
            d["class_cov_count"] = class_cov_count
            d["cov"] = cov_count / max(N, 1.0)
            d["supp"] = (np.array(class_cov_count, dtype=float) / max(N, 1.0)).tolist()
            d["conf"] = (np.array(class_cov_count, dtype=float) / max(cov_count, 1.0)).tolist()
        else:
            # Fallback: keep approximate counts when we cannot materialize cov_set
            class_cov = (post * cov_count_approx).tolist()
            d["class_cov_count"] = class_cov
            d["cov_count"] = float(cov_count_approx)
            d["cov"] = float(cov_approx)
            d["supp"] = (np.array(class_cov, dtype=float) / max(N, 1.0)).tolist()
            d["conf"] = post.tolist()

        # Always attach probabilistic class distribution for optional probabilistic inference.
        d["class_dist"] = post.tolist()
        d["conf_lb"] = None
        return d
