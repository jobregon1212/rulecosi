"""Probabilistic rule heuristics for RCProb.

:class:`RuleHeuristicsProb` extends :class:`RuleHeuristics` with:

    - a smoothed class prior and smoothed atomic likelihoods P(a | y)
      (additive smoothing with strength eta, ``nb_alpha``);
    - a Naive Bayes posterior over the conditions of a rule, used during
      the search when the corresponding ``em_*`` toggle is 'approx';
    - the probability vectors attached to the final rules
      (:meth:`rule_probabilities`).

Each search stage can use exact counting (bitset AND and popcount, as in
RuleCOSI+) or the Naive Bayes approximation:

    - em_merge_filter : early rejection of merge candidates;
    - em_merge_score  : scoring of the surviving merge candidates;
    - em_pessimistic  : pessimistic error in rule generalization.

Sequential covering always uses exact counts.

When the three search toggles are 'exact', the computations are those of
:class:`RuleHeuristics` and the Naive Bayes tables are not built during the
search.
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, Iterable, Optional

import numpy as np

from .rule_heuristics import RuleHeuristics


class RuleHeuristicsProb(RuleHeuristics):
    """Rule heuristics with Naive Bayes estimates and rule probabilities.

    Parameters
    ----------
    nb_alpha : float, default=1.0
        Additive smoothing strength (eta) of the class prior and of the
        atomic likelihoods.

    tau : float, default=0.0
        Prior strength of the m-estimate. The effective strength of a rule
        is min(tau, N_r). tau=0 gives the empirical class frequencies.

    mix_n0 : float, default=50.0
        Support n0 at which the Naive Bayes estimate and the m-estimate
        receive equal weight, lambda(r) = N_r / (N_r + n0).

    em_merge_filter : {'exact', 'approx'}, default='approx'
        Early rejection of merge candidates. 'approx' uses the upper bound
        min(N_1, N_2) / N on the coverage of the intersection and the Naive
        Bayes posterior; 'exact' computes the intersection bitset and its
        counts.

    em_merge_score : {'exact', 'approx'}, default='approx'
        Scoring of the surviving merge candidates. 'approx' uses the
        independence estimate N_1 N_2 / N for coverage and the Naive Bayes
        posterior for confidence; 'exact' uses the intersection counts.

    em_pessimistic : {'exact', 'approx'}, default='approx'
        Statistics used by the pessimistic error during generalization
        (read by :class:`RuleCOSIClassifier`). 'approx' uses
        :meth:`estimate_conditions_heuristics`, 'exact' uses
        :meth:`get_conditions_heuristics`.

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
                 eps: float = 1e-12,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_alpha = float(nb_alpha)
        self.tau = float(tau)
        self.mix_n0 = float(mix_n0)
        self.eps = float(eps)

        for name, val in (('em_merge_filter', em_merge_filter),
                          ('em_merge_score', em_merge_score),
                          ('em_pessimistic', em_pessimistic)):
            if val not in ('exact', 'approx'):
                raise ValueError(
                    f"{name} must be 'exact' or 'approx', got {val!r}.")
        self.em_merge_filter = em_merge_filter
        self.em_merge_score = em_merge_score
        self.em_pessimistic = em_pessimistic

        self._nb_tables_needed = any(
            v == 'approx' for v in (em_merge_filter,
                                    em_merge_score,
                                    em_pessimistic))

        self._log_prior: Optional[np.ndarray] = None          # shape (K,)
        self._log_p_cond_given_y: Dict[int, np.ndarray] = {}  # cond_id -> (K,)
        self._log_p_cond: Dict[int, float] = {}               # cond_id -> log P(a)
        self._class_counts: Optional[np.ndarray] = None       # shape (K,)
        self._N: Optional[int] = None

    def initialize_sets(self, float_feats=None, cat_feats=None):
        super().initialize_sets()
        self._N = int(self.X.shape[0])
        if self._nb_tables_needed:
            self._init_nb_tables()

    def _init_nb_tables(self):
        """Precompute log P(y), log P(a | y) for every atomic condition and
        the marginal log P(a) used by the coverage approximation.
        """
        K = self.n_classes
        N = self.X.shape[0]
        self._N = int(N)

        class_counts = np.zeros(K, dtype=float)
        for k in range(K):
            class_counts[k] = float(
                self.bitarray_.get_number_ones(self.training_bit_sets[k]))
        self._class_counts = class_counts

        alpha0 = self.nb_alpha
        prior = (class_counts + alpha0) / (class_counts.sum() + K * alpha0)
        prior = np.clip(prior, self.eps, 1.0)
        self._log_prior = np.log(prior)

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

            p_marg = (n_cond_total + self.nb_alpha) / (N + 2.0 * self.nb_alpha)
            p_marg = min(max(p_marg, self.eps), 1.0)
            self._log_p_cond[int(cond_id)] = math.log(p_marg)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        expz = np.exp(z)
        s = np.sum(expz)
        if s <= 0:
            return np.ones_like(expz) / expz.size
        return expz / s

    def _mix_lambda(self, cov_count: float) -> float:
        """Weight of the Naive Bayes estimate, N_r / (N_r + n0). With
        n0 <= 0 the mixture is the Naive Bayes estimate alone.
        """
        n0 = self.mix_n0
        if n0 <= 0:
            return 1.0
        lam = cov_count / (cov_count + n0)
        return float(min(max(lam, 0.0), 1.0))

    def _get_log_p_cond_given_y(self, cond_id: int) -> np.ndarray:
        """log P(a | y) for a condition, computed on demand if the condition
        was not in the condition map at initialization.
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

    def _m_estimate(self, counts: np.ndarray, prior=None) -> np.ndarray:
        """m-estimate of the class distribution of a rule with class counts
        ``counts``: (N_{r,y} + tau_r q_y) / (N_r + tau_r), tau_r = min(tau,
        N_r). ``prior`` is q; a uniform prior is used if it is None.
        """
        K = self.n_classes
        counts = counts.astype(float)
        cov_count = float(counts.sum())

        if self.tau <= 0:
            if cov_count <= 0:
                return np.ones(K) / K
            return counts / cov_count

        tau_eff = min(self.tau, cov_count)

        if prior is not None:
            prior_p = np.asarray(prior, dtype=float).reshape((K,))
            prior_p = prior_p / max(prior_p.sum(), self.eps)
        else:
            prior_p = np.ones(K, dtype=float) / K

        alpha = tau_eff * prior_p + self.eps
        post = counts + alpha
        post = post / max(post.sum(), self.eps)
        return post

    def estimate_conditions_heuristics(self, conditions, not_cov_mask=None):
        """Approximate heuristics used in generalization: coverage is N times
        the product of the marginal P(a) of the conditions, and the class
        distribution is the Naive Bayes posterior. No bitset operation.
        """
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
        post = self._softmax(self._log_prior + evidence)

        log_cov = 0.0
        for cid in cond_ids:
            log_cov += self._log_p_cond.get(cid, math.log(self.eps))
        cov_count = math.exp(log_cov) * N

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

    def get_conditions_heuristics(self, conditions, not_cov_mask=None):
        """Exact heuristics of the parent class. When the Naive Bayes tables
        are used, the condition ids and their accumulated log evidence are
        added, so that a later merge can reuse them.
        """
        d, not_cov_mask = super().get_conditions_heuristics(
            conditions, not_cov_mask=not_cov_mask)
        d["class_dist"] = None
        if not self._nb_tables_needed:
            return d, not_cov_mask
        cond_ids = frozenset([int(c[0]) for c in conditions])
        d["cond_ids"] = cond_ids
        d["nb_evidence"] = self._sum_log_p_cond_given_y(cond_ids)
        d["conf_lb"] = None
        return d, not_cov_mask

    def rule_probabilities(self, rule, q_r=None):
        """Probability vectors of ``rule`` computed on the full training set.

        - 'empirical': class frequencies of the covered records,
          N_{r,y} / N_r;
        - 'mixture': lambda(r) p_NB + (1 - lambda(r)) p_e, where p_e is the
          m-estimate with local class distribution ``q_r`` (uniform if
          None);
        - 'ensemble': ``rule.ens_class_dist``.

        The Naive Bayes tables are built here if the search did not need
        them. Returns ``(probabilities, cov_count)``.
        """
        if self._log_prior is None:
            self._init_nb_tables()
        d, _ = RuleHeuristics.get_conditions_heuristics(self, rule.A)
        counts = np.array(d["class_cov_count"], dtype=float)
        cov_count = float(d["cov_count"])
        out = {}
        if cov_count > 0:
            emp = np.clip(counts / cov_count, self.eps, 1.0)
            out['empirical'] = emp / max(emp.sum(), self.eps)
            # condition ids vary between processes; summing in a fixed
            # order makes the result bitwise reproducible
            ordered = sorted(rule.A, key=lambda c: (
                c[1].att_index, c[1].op.__name__, c[1].value))
            cond_ids = [int(c[0]) for c in ordered]
            post_nb = self._softmax(
                self._log_prior + self._sum_log_p_cond_given_y(cond_ids))
            post_m = self._m_estimate(counts, prior=q_r)
            lam = self._mix_lambda(cov_count)
            mixture = lam * post_nb + (1.0 - lam) * post_m
            mixture = np.clip(mixture, self.eps, 1.0)
            out['mixture'] = mixture / max(mixture.sum(), self.eps)
        if rule.ens_class_dist is not None:
            out['ensemble'] = np.asarray(rule.ens_class_dist, dtype=float).reshape(
                (self.n_classes,))
        return out, cov_count

    def combine_heuristics(self, heuristics_dict1, heuristics_dict2,
                           cov_threshold: Optional[float] = None,
                           conf_threshold: Optional[float] = None,
                           cond_ids: Optional[FrozenSet[int]] = None):
        """Heuristics of the conjunction of two rules.

        ``em_merge_filter`` decides how candidates are rejected early and
        ``em_merge_score`` how the survivors are scored (see the class
        parameters). ``cond_ids`` is the simplified antecedent of the merged
        rule; the evidence of conditions removed by the simplification is
        not counted. A candidate whose intersection is empty is returned with
        zero coverage; one rejected by the filter also has ``'rejected_by'``
        set to 'coverage' or 'confidence'.
        """
        if not self._nb_tables_needed:
            d = super().combine_heuristics(heuristics_dict1, heuristics_dict2)
            d["class_dist"] = None
            return d

        K = self.n_classes
        N = float(self._N if self._N is not None else self.X.shape[0])

        cids1: FrozenSet[int] = heuristics_dict1.get("cond_ids", frozenset())
        cids2: FrozenSet[int] = heuristics_dict2.get("cond_ids", frozenset())
        union_ids = cids1 | cids2
        inter_ids = cids1 & cids2
        removed_ids = frozenset()
        if cond_ids is not None:
            removed_ids = union_ids - frozenset(cond_ids)
            union_ids = frozenset(cond_ids)

        e1 = heuristics_dict1.get("nb_evidence", np.zeros(K))
        e2 = heuristics_dict2.get("nb_evidence", np.zeros(K))
        e_inter = self._sum_log_p_cond_given_y(inter_ids) if inter_ids else 0.0
        evidence = e1 + e2 - e_inter
        if removed_ids:
            evidence = evidence - self._sum_log_p_cond_given_y(removed_ids)
        post = self._softmax(self._log_prior + evidence)
        conf_max = float(np.max(post))

        n1 = float(heuristics_dict1.get("cov_count", 0.0))
        n2 = float(heuristics_dict2.get("cov_count", 0.0))

        cov_set1 = heuristics_dict1.get("cov_set", None)
        cov_set2 = heuristics_dict2.get("cov_set", None)

        def _materialize_cov_set():
            if cov_set1 is None or cov_set2 is None:
                return None
            cs = [None] * (K + 1)
            for i in range(K + 1):
                cs[i] = cov_set1[i] & cov_set2[i]
            return cs

        # early rejection without bitset operations
        if self.em_merge_filter == 'approx':
            cov_upper = min(n1, n2) / max(N, 1.0)
            if cov_threshold is not None and cov_upper < float(cov_threshold):
                return self._empty_combine_dict(union_ids, evidence,
                                                'coverage')
            if conf_threshold is not None and conf_max < float(conf_threshold):
                return self._empty_combine_dict(union_ids, evidence,
                                                'confidence')

        # the intersection is needed by sequential covering in every mode;
        # an empty one is discarded
        cov_set = _materialize_cov_set()
        exact_counts = None
        if cov_set is not None:
            cov_count_exact = float(
                self.bitarray_.get_number_ones(cov_set[-1]))
            if cov_count_exact == 0:
                return self._empty_combine_dict(union_ids, evidence)
            if self.em_merge_filter == 'exact':
                cov_exact = cov_count_exact / max(N, 1.0)
                if cov_threshold is not None and cov_exact < float(cov_threshold):
                    return self._empty_combine_dict(union_ids, evidence,
                                                    'coverage')
                ccc = [float(self.bitarray_.get_number_ones(cov_set[i]))
                       for i in range(K)]
                exact_counts = (cov_count_exact, ccc)
                # precision of the most frequent class
                if conf_threshold is not None:
                    conf_exact = max(ccc) / cov_count_exact
                    if conf_exact < float(conf_threshold):
                        return self._empty_combine_dict(
                            union_ids, evidence, 'confidence')
        elif self.em_merge_filter == 'exact':
            cov_upper = min(n1, n2) / max(N, 1.0)
            if cov_threshold is not None and cov_upper < float(cov_threshold):
                return self._empty_combine_dict(union_ids, evidence,
                                                'coverage')

        # scoring of the surviving candidates
        d = self.create_empty_heuristics_dict()
        d["cond_ids"] = union_ids
        d["nb_evidence"] = evidence

        if self.em_merge_score == 'exact':
            d["cov_set"] = cov_set
            if cov_set is not None:
                if exact_counts is not None:
                    cov_count, ccc = exact_counts
                else:
                    cov_count = float(self.bitarray_.get_number_ones(cov_set[-1]))
                    if cov_count <= 0:
                        d["class_dist"] = None
                        d["conf_lb"] = None
                        return d
                    ccc = [float(self.bitarray_.get_number_ones(cov_set[i]))
                           for i in range(K)]
                n_ = max(N, 1.0)
                d["cov_count"] = cov_count
                d["class_cov_count"] = ccc
                d["cov"] = cov_count / n_
                d["supp"] = [c / n_ for c in ccc]
                d["conf"] = [c / cov_count for c in ccc]
            else:
                cov_count_approx = (n1 * n2) / max(N, 1.0)
                d["cov_count"] = cov_count_approx
                d["cov"] = cov_count_approx / max(N, 1.0)
                class_cov = (post * cov_count_approx).tolist()
                d["class_cov_count"] = class_cov
                d["supp"] = (np.array(class_cov) / max(N, 1.0)).tolist()
                d["conf"] = post.tolist()
        else:
            cov_count_approx = (n1 * n2) / max(N, 1.0)
            d["cov_count"] = cov_count_approx
            d["cov"] = cov_count_approx / max(N, 1.0)
            d["cov_set"] = cov_set
            class_cov = (post * cov_count_approx).tolist()
            d["class_cov_count"] = class_cov
            d["supp"] = (np.array(class_cov) / max(N, 1.0)).tolist()
            d["conf"] = post.tolist()

        d["class_dist"] = None
        d["conf_lb"] = None
        return d

    def _empty_combine_dict(self, union_ids, evidence, rejected_by=None):
        """Heuristics of a rejected candidate: zero coverage, with the reason
        ('coverage' or 'confidence') when the merge filter rejected it."""
        d = self.create_empty_heuristics_dict()
        if rejected_by is not None:
            d["rejected_by"] = rejected_by
        d["cond_ids"] = union_ids
        d["nb_evidence"] = evidence
        d["class_dist"] = None
        d["conf_lb"] = None
        return d
