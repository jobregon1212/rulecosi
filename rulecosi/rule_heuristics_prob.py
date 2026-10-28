"""Probabilistic rule heuristics for RuleCOSI (RCProb).

This module implements the probabilistic heuristic computations used by
RCProb. It extends :class:`RuleHeuristics` by replacing several count-based
heuristics with Bayesian-smoothed estimates:

    - Class priors are estimated with additive (Dirichlet) smoothing.
    - Atomic class-conditional likelihoods P(a | y) are estimated with
      additive (Beta) smoothing.
    - Rule confidence is obtained from a Naive Bayes posterior over the
      precomputed per-condition log-likelihoods.
    - For rules with empirical class counts, a hybrid posterior is used that
      mixes the Naive Bayes posterior with a leaf-informed Dirichlet
      posterior, with a support-adaptive weight lambda(r) = cov / (cov + n0).

The smoothing parameter eta is shared between priors and likelihoods
(self.nb_alpha). tau controls the strength of leaf-informed shrinkage and
n0 controls the transition between Naive Bayes and leaf-informed estimates.

Three per-stage toggles control whether each computation path uses exact
empirical counting (bitset AND + popcount, as in RC+) or the cheap NB-based
approximation:

    - em_merge_filter : early rejection during rule merging.
    - em_merge_score  : survivor scoring during rule merging.
    - em_pessimistic  : pessimistic error estimation in rule generalization.

The values are the strings 'exact' or 'approx'. When all three are 'exact',
the heuristics object is numerically equivalent to RC+'s plain
:class:`RuleHeuristics` (modulo the leaf-informed posterior, which only
activates when tau > 0). The NB lookup tables are skipped entirely in that
case to avoid the precomputation cost.
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, Iterable, Optional

import numpy as np

from .rule_heuristics import RuleHeuristics


class RuleHeuristicsProb(RuleHeuristics):
    """Probabilistic heuristics with Naive Bayes merging and leaf-informed
    smoothing.

    Parameters
    ----------
    nb_alpha : float, default=1.0
        Additive smoothing parameter (eta in the paper) shared by the
        Dirichlet class prior and the Beta class-conditional likelihoods.

    tau : float, default=0.0
        Strength of the leaf-informed Dirichlet shrinkage applied to rules
        with empirical class counts. tau=0 disables shrinkage.

    mix_n0 : float, default=50.0
        Support-adaptive mixing parameter (n0 in the paper). Controls the
        transition between the Naive Bayes posterior and the leaf-informed
        posterior via lambda(r) = cov(r) / (cov(r) + n0).

    em_merge_filter : {'exact', 'approx'}, default='approx'
        Strategy for early rejection of merge candidates. 'approx' uses an
        upper bound on overlap coverage (min(n1, n2) / N) and the NB
        posterior, with no bitset operations. 'exact' performs the bitset
        AND and popcount before deciding.

    em_merge_score : {'exact', 'approx'}, default='approx'
        Strategy for scoring merge survivors. 'approx' writes the NB
        posterior into conf and the independence-product estimate into cov,
        with no bitset operations. 'exact' performs the bitset AND and
        popcount to produce empirical conf/cov.

    em_pessimistic : {'exact', 'approx'}, default='approx'
        Strategy used by the orchestrator's pessimistic error step. Stored
        on this object so that :class:`RuleCOSIClassifier` can dispatch on
        it via the public attribute. 'approx' uses
        :meth:`estimate_conditions_heuristics`; 'exact' uses
        :meth:`get_conditions_heuristics`.

    em_seq_covering : {'exact', 'approx'}, default='exact'
        Whether downstream sequential covering will need exact bitset
        operations. When 'exact', merge survivors materialize their
        intersection bitset (cov_set) even if ``em_merge_score`` is
        'approx', because sequential covering relies on bitset masking.
        Computing cov_set is much cheaper than popcounting it, so this
        keeps the merge-score approximation meaningful.

    eps : float, default=1e-12
        Numerical floor for probabilities and normalizations.
    """

    def __init__(self, *args,
                 nb_alpha: float = 1.0,
                 tau: float = 0.0,
                 mix_n0: float = 50.0,
                 em_merge_filter: str = 'approx',
                 em_merge_score: str = 'approx',
                 em_pessimistic: str = 'approx',
                 em_seq_covering: str = 'exact',
                 eps: float = 1e-12,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_alpha = float(nb_alpha)
        self.tau = float(tau)
        self.mix_n0 = float(mix_n0)
        self.eps = float(eps)

        for name, val in (('em_merge_filter', em_merge_filter),
                          ('em_merge_score', em_merge_score),
                          ('em_pessimistic', em_pessimistic),
                          ('em_seq_covering', em_seq_covering)):
            if val not in ('exact', 'approx'):
                raise ValueError(
                    f"{name} must be 'exact' or 'approx', got {val!r}.")
        self.em_merge_filter = em_merge_filter
        self.em_merge_score = em_merge_score
        self.em_pessimistic = em_pessimistic
        self.em_seq_covering = em_seq_covering

        # Survivors need a materialized cov_set when either the merge score
        # itself is exact, or when sequential covering will rely on bitset
        # masking. Computing cov_set is cheap (one bitset AND); popcounting
        # it is the expensive part, which is what 'approx' merge_score
        # actually avoids.
        self._need_cov_set = (em_merge_score == 'exact'
                              or em_seq_covering == 'exact')

        # The NB tables are only needed when at least one toggle uses the
        # approximate path; otherwise we can skip the precomputation.
        self._nb_tables_needed = any(
            v == 'approx' for v in (em_merge_filter,
                                    em_merge_score,
                                    em_pessimistic))

        # Naive Bayes tables, populated by _init_nb_tables() when needed.
        self._log_prior: Optional[np.ndarray] = None         # shape (K,)
        self._log_p_cond_given_y: Dict[int, np.ndarray] = {}  # cond_id -> (K,)
        self._log_p_cond: Dict[int, float] = {}              # cond_id -> log P(cond=1)
        self._class_counts: Optional[np.ndarray] = None       # shape (K,)
        self._N: Optional[int] = None

    # ------------------------------------------------------------------ #
    # Initialization                                                     #
    # ------------------------------------------------------------------ #

    def initialize_sets(self, float_feats=None, cat_feats=None):
        super().initialize_sets()
        # The NB lookup tables are only used by the 'approx' paths. When
        # every toggle is 'exact' (RC+-equivalent behavior) we can skip the
        # precomputation entirely. _N is still needed because the merge-time
        # upper bound min(n1, n2) / N uses it.
        self._N = int(self.X.shape[0])
        if self._nb_tables_needed:
            self._init_nb_tables()

    def _init_nb_tables(self):
        """Precompute log P(y), log P(a | y) for every atomic condition and
        the marginal log P(a) used for coverage approximations.
        """
        K = self.n_classes
        N = self.X.shape[0]
        self._N = int(N)

        class_counts = np.zeros(K, dtype=float)
        for k in range(K):
            class_counts[k] = float(
                self.bitarray_.get_number_ones(self.training_bit_sets[k]))
        self._class_counts = class_counts

        # smoothed class prior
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
                n_cond_y = float(self.bitarray_.get_number_ones(
                    self._cond_cov_dict[k][cond_id]))
                n_cond_total += n_cond_y

                p = (n_cond_y + self.nb_alpha) / (n_y + 2.0 * self.nb_alpha)
                p = min(max(p, self.eps), 1.0)
                arr[k] = math.log(p)

            self._log_p_cond_given_y[int(cond_id)] = arr

            # marginal P(cond=1) with the same smoothing
            p_marg = (n_cond_total + self.nb_alpha) / (N + 2.0 * self.nb_alpha)
            p_marg = min(max(p_marg, self.eps), 1.0)
            self._log_p_cond[int(cond_id)] = math.log(p_marg)

    # ------------------------------------------------------------------ #
    # Internal math helpers                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        expz = np.exp(z)
        s = np.sum(expz)
        if s <= 0:
            return np.ones_like(expz) / expz.size
        return expz / s

    def _mix_lambda(self, cov_count: float) -> float:
        """Weight for the NB posterior in the hybrid:
        post = lam * post_nb + (1 - lam) * post_smooth.

        Uses lam = cov_count / (cov_count + n0). When n0 <= 0 the hybrid
        reduces to the pure NB posterior.
        """
        n0 = self.mix_n0
        if n0 <= 0:
            return 1.0
        lam = cov_count / (cov_count + n0)
        return float(min(max(lam, 0.0), 1.0))

    def _get_log_p_cond_given_y(self, cond_id: int) -> np.ndarray:
        """Lazy lookup with on-demand computation in case the condition was
        not seen at initialization (safety fallback).
        """
        cond_id = int(cond_id)
        v = self._log_p_cond_given_y.get(cond_id, None)
        if v is not None:
            return v

        K = self.n_classes
        if self._class_counts is None:
            self._class_counts = np.zeros(K, dtype=float)
            for k in range(K):
                self._class_counts[k] = float(
                    self.bitarray_.get_number_ones(self.training_bit_sets[k]))

        arr = np.zeros(K, dtype=float)
        for k in range(K):
            n_y = float(self._class_counts[k])
            n_cond_y = float(self.bitarray_.get_number_ones(
                self._cond_cov_dict[k][cond_id]))
            p = (n_cond_y + self.nb_alpha) / (n_y + 2.0 * self.nb_alpha)
            p = min(max(p, self.eps), 1.0)
            arr[k] = math.log(p)

        self._log_p_cond_given_y[cond_id] = arr
        return arr

    def _sum_log_p_cond_given_y(self, cond_ids: Iterable[int]) -> np.ndarray:
        s = np.zeros(self.n_classes, dtype=float)
        for cid in cond_ids:
            s += self._get_log_p_cond_given_y(int(cid))
        return s

    def _leaf_informed_posterior_mean(self, counts: np.ndarray, rule) -> np.ndarray:
        """Dirichlet posterior mean with prior taken from rule.local_class_dist
        (leaf-level statistics from the original ensemble) and strength tau.
        Falls back to a symmetric prior if no local distribution is available.
        """
        K = self.n_classes
        counts = counts.astype(float)
        cov_count = float(counts.sum())

        if self.tau <= 0:
            if cov_count <= 0:
                return np.ones(K) / K
            return counts / cov_count

        # cap tau by cov_count so shrinkage cannot overwhelm the data
        tau_eff = min(self.tau, cov_count)

        if rule is not None and getattr(rule, "local_class_dist", None) is not None:
            prior_p = np.array(rule.local_class_dist, dtype=float).reshape((K,))
            prior_p = prior_p / max(prior_p.sum(), self.eps)
        else:
            prior_p = np.ones(K, dtype=float) / K

        alpha = tau_eff * prior_p + self.eps
        post = counts + alpha
        post = post / max(post.sum(), self.eps)
        return post

    # ------------------------------------------------------------------ #
    # Heuristic computation                                              #
    # ------------------------------------------------------------------ #

    def estimate_conditions_heuristics(self, conditions, not_cov_mask=None, rule=None):
        """Cheap approximate heuristics used inside the generalization loop.

        No bitset operations and no popcount. Coverage is approximated by the
        product of marginal P(a) under independence, and the class
        distribution is the Naive Bayes posterior.
        """
        K = self.n_classes
        N = float(self._N if self._N is not None else self.X.shape[0])

        cond_ids = [int(c[0]) if not isinstance(c, int) else int(c)
                    for c in conditions]

        if len(cond_ids) == 0:
            d = self.create_empty_heuristics_dict()
            d["cov_count"] = N if not_cov_mask is None else float(np.sum(not_cov_mask))
            post = np.exp(self._log_prior - np.max(self._log_prior))
            post = post / max(np.sum(post), self.eps)
            d["class_cov_count"] = (post * d["cov_count"]).tolist()
            d["class_dist"] = post.tolist()
            d["conf"] = post.tolist()
            return d

        evidence = self._sum_log_p_cond_given_y(cond_ids)
        logits = self._log_prior + evidence
        post = self._softmax(logits)

        # coverage probability under independence assumption on marginals
        log_cov = 0.0
        for cid in cond_ids:
            log_cov += self._log_p_cond.get(cid, math.log(self.eps))
        cov_prob = math.exp(log_cov)
        cov_count = cov_prob * N

        # scale by remaining uncovered fraction when a mask is provided
        if not_cov_mask is not None:
            rem = float(np.sum(not_cov_mask))
            cov_count *= (rem / max(N, 1.0))

        d = self.create_empty_heuristics_dict()
        d["cov_count"] = float(cov_count)
        d["class_cov_count"] = (post * cov_count).tolist()
        d["class_dist"] = post.tolist()
        d["conf"] = post.tolist()
        d["conf_lb"] = None
        return d

    def get_conditions_heuristics(self, conditions, not_cov_mask=None, rule=None):
        """Exact coverage and counts (via the parent class). When the NB
        tables are available the class distribution is a hybrid of the NB
        posterior and the leaf-informed posterior; otherwise (pure exact
        mode) the class distribution is the empirical frequency.
        """
        d, not_cov_mask = super().get_conditions_heuristics(
            conditions, not_cov_mask=not_cov_mask)

        cond_ids = frozenset([int(c[0]) for c in conditions])
        d["cond_ids"] = cond_ids

        if self._nb_tables_needed:
            # cache NB evidence so a later merge can be O(K) + O(|overlap|)
            evidence = self._sum_log_p_cond_given_y(cond_ids)
        else:
            evidence = np.zeros(self.n_classes)
        d["nb_evidence"] = evidence

        if d["cov_count"] == 0:
            d["class_dist"] = None
            d["conf_lb"] = None
            return d, not_cov_mask

        counts = np.array(d["class_cov_count"], dtype=float)
        cov_count = float(d.get("cov_count", float(counts.sum())))

        if self._nb_tables_needed:
            # NB posterior from atomic evidence
            logits = self._log_prior + evidence
            post_nb = self._softmax(logits)

            # leaf-informed posterior from empirical counts
            post_smooth = self._leaf_informed_posterior_mean(counts, rule=rule)

            # support-adaptive mixture
            lam = self._mix_lambda(cov_count)
            post = lam * post_nb + (1.0 - lam) * post_smooth
            d["prob_mix_lambda"] = lam
        else:
            # No NB tables: use empirical frequencies, optionally with
            # leaf-informed shrinkage when tau > 0.
            if self.tau > 0:
                post = self._leaf_informed_posterior_mean(counts, rule=rule)
            else:
                post = counts / max(cov_count, self.eps)

        post = np.clip(post, self.eps, 1.0)
        post = post / max(post.sum(), self.eps)

        d["class_dist"] = post.tolist()
        d["conf_lb"] = None
        return d, not_cov_mask

    def rule_is_accurate(self, rule, not_cov_samples):
        """Override to support the 'approx' sequential covering path.

        When ``em_seq_covering == 'approx'`` the rule is judged on its
        carried (possibly approximate) conf/cov and ``not_cov_samples`` is
        left unchanged, so no bitset masking is performed. When 'exact'
        the parent implementation is used.
        """
        if self.em_seq_covering == 'exact':
            return super().rule_is_accurate(rule, not_cov_samples)

        # approx path: judge against carried stats, no masking
        if self.bitarray_.get_number_ones(not_cov_samples) == 0:
            return False, not_cov_samples
        if (rule.conf > self.conf_threshold
                and rule.cov > self.cov_threshold):
            return True, not_cov_samples
        return False, not_cov_samples

    def compute_rule_heuristics(self, ruleset, not_cov_mask=None,
                                sequential_covering=False, recompute=False):
        """Override the recompute path so the rule object is passed down,
        allowing leaf-informed smoothing during pruning. Other paths
        delegate to the parent implementation.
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

    # ------------------------------------------------------------------ #
    # Merge-time combination                                             #
    # ------------------------------------------------------------------ #

    def combine_heuristics(self, heuristics_dict1, heuristics_dict2,
                           cov_threshold: Optional[float] = None,
                           conf_threshold: Optional[float] = None):
        """Combine two rules at merge time.

        The behavior is controlled by ``self.em_merge_filter`` (how
        candidates are rejected before exact computation) and
        ``self.em_merge_score`` (how survivors are scored):

            - 'approx' filter: reject using the cheap upper bound
              min(n1, n2) / N on intersection coverage and the NB
              posterior conf, with no bitset operations.
            - 'exact' filter: always materialize the intersection bitset
              and popcount before deciding.
            - 'approx' score: write the NB posterior into conf and the
              independence-product estimate into cov, without bitset
              operations.
            - 'exact' score: materialize the intersection bitset, popcount,
              and write empirical conf/cov.

        The NB posterior is always attached as ``class_dist`` for
        probabilistic inference, regardless of toggle settings.
        """
        K = self.n_classes
        N = float(self._N if self._N is not None else self.X.shape[0])

        cids1: FrozenSet[int] = heuristics_dict1.get("cond_ids", frozenset())
        cids2: FrozenSet[int] = heuristics_dict2.get("cond_ids", frozenset())
        union_ids = cids1 | cids2
        inter_ids = cids1 & cids2

        # NB evidence and posterior are computed unconditionally when NB
        # tables exist (i.e. at least one toggle is 'approx'). When all
        # toggles are 'exact', evidence stays at the zero default and the
        # NB posterior is not used.
        if self._nb_tables_needed:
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
        else:
            evidence = np.zeros(K)
            post = None
            conf_max = None

        n1 = float(heuristics_dict1.get("cov_count", 0.0))
        n2 = float(heuristics_dict2.get("cov_count", 0.0))

        # cov_set is needed for any 'exact' branch (filter or score), and
        # also to record exact coverage on survivors of the 'approx' filter
        # path when the score is 'exact'.
        cov_set1 = heuristics_dict1.get("cov_set", None)
        cov_set2 = heuristics_dict2.get("cov_set", None)

        def _materialize_cov_set():
            if cov_set1 is None or cov_set2 is None:
                return None
            cs = [None] * (K + 1)
            for i in range(K + 1):
                cs[i] = cov_set1[i] & cov_set2[i]
            return cs

        # ---------------- early rejection ----------------
        if self.em_merge_filter == 'approx':
            # cheap upper bound on overlap, no popcount
            cov_upper = min(n1, n2) / max(N, 1.0)
            if cov_threshold is not None and cov_upper < float(cov_threshold):
                return self._empty_combine_dict(union_ids, evidence)
            if conf_threshold is not None and conf_max is not None \
                    and conf_max < float(conf_threshold):
                return self._empty_combine_dict(union_ids, evidence)
            cov_set = None  # may be materialized below if score == 'exact'
        else:
            # exact filter: compute cov_set + popcount, then test
            cov_set = _materialize_cov_set()
            if cov_set is None:
                # parent cov_sets unavailable, fall back to upper bound
                cov_upper = min(n1, n2) / max(N, 1.0)
                if cov_threshold is not None and cov_upper < float(cov_threshold):
                    return self._empty_combine_dict(union_ids, evidence)
            else:
                cov_count_exact = float(
                    self.bitarray_.get_number_ones(cov_set[-1]))
                cov_exact = cov_count_exact / max(N, 1.0)
                if cov_threshold is not None and cov_exact < float(cov_threshold):
                    return self._empty_combine_dict(union_ids, evidence)
                if cov_count_exact > 0 and conf_threshold is not None:
                    # use the exact class with highest count
                    ccc = [float(self.bitarray_.get_number_ones(cov_set[i]))
                           for i in range(K)]
                    conf_exact = max(ccc) / cov_count_exact
                    if conf_exact < float(conf_threshold):
                        return self._empty_combine_dict(union_ids, evidence)

        # ---------------- survivor scoring ----------------
        d = self.create_empty_heuristics_dict()
        d["cond_ids"] = union_ids
        d["nb_evidence"] = evidence

        if self.em_merge_score == 'exact':
            if cov_set is None:
                cov_set = _materialize_cov_set()
            d["cov_set"] = cov_set
            if cov_set is not None:
                cov_count = float(self.bitarray_.get_number_ones(cov_set[-1]))
                if cov_count <= 0:
                    d["class_dist"] = None
                    d["conf_lb"] = None
                    return d
                ccc = [float(self.bitarray_.get_number_ones(cov_set[i]))
                       for i in range(K)]
                d["cov_count"] = cov_count
                d["class_cov_count"] = ccc
                d["cov"] = cov_count / max(N, 1.0)
                d["supp"] = (np.array(ccc, dtype=float) / max(N, 1.0)).tolist()
                d["conf"] = (np.array(ccc, dtype=float) / max(cov_count, 1.0)).tolist()
            else:
                # No parent cov_sets — fall back to approximation.
                cov_count_approx = (n1 * n2) / max(N, 1.0)
                d["cov_count"] = cov_count_approx
                d["cov"] = cov_count_approx / max(N, 1.0)
                if post is not None:
                    class_cov = (post * cov_count_approx).tolist()
                    d["class_cov_count"] = class_cov
                    d["supp"] = (np.array(class_cov) / max(N, 1.0)).tolist()
                    d["conf"] = post.tolist()
        else:
            # approx scoring: independence-product cov, NB posterior conf.
            # cov_set is still materialized when downstream sequential
            # covering will need it (computing the bitset AND is cheap;
            # what we skip is the popcount and the writing of empirical
            # conf/cov).
            cov_count_approx = (n1 * n2) / max(N, 1.0)
            d["cov_count"] = cov_count_approx
            d["cov"] = cov_count_approx / max(N, 1.0)
            if self._need_cov_set:
                if cov_set is None:
                    cov_set = _materialize_cov_set()
                d["cov_set"] = cov_set
            else:
                d["cov_set"] = None
            if post is not None:
                class_cov = (post * cov_count_approx).tolist()
                d["class_cov_count"] = class_cov
                d["supp"] = (np.array(class_cov) / max(N, 1.0)).tolist()
                d["conf"] = post.tolist()

        # NB posterior is always attached for probabilistic inference when
        # it is available.
        d["class_dist"] = post.tolist() if post is not None else None
        d["conf_lb"] = None
        return d

    def _empty_combine_dict(self, union_ids, evidence):
        """Helper for rejected merge candidates."""
        d = self.create_empty_heuristics_dict()
        d["cond_ids"] = union_ids
        d["nb_evidence"] = evidence
        d["class_dist"] = None
        d["conf_lb"] = None
        return d
