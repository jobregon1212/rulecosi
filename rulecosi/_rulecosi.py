"""RuleCOSI rule extractor.

This module contains the RuleCOSI extractor for classification problems.

The module structure is the following:

- The `BaseRuleCOSI` base class implements a common ``fit`` method
  for all the estimators in the module. This is done because in the future,
  the algorithm will work with regression problems as well.

- :class:`rulecosi.RuleCOSIClassifier` implements rule extraction from a
   variety of ensembles for classification problems.

"""

# Authors: Josue Obregon <jobregon@seoultech.ac.kr>
# License: MIT

import copy
import time
from collections import Counter
from abc import abstractmethod, ABCMeta
from math import sqrt
from operator import attrgetter

import numpy as np
import pandas as pd

import scipy.stats as st

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import GradientBoostingRegressor

from rulecosi.rules import Rule, RuleSet
from .rule_extraction import RuleExtractorFactory
from .rule_heuristics_prob import RuleHeuristicsProb
# .rulelat needs optional packages; it is imported in the RuleLat methods.


def _ensemble_type(ensemble):
    """ Return the ensemble type

    :param ensemble:
    :return:
    """
    if isinstance(ensemble, (BaggingClassifier, RandomForestClassifier)):
        return 'bagging'
    elif isinstance(ensemble, GradientBoostingClassifier):
        return 'gbt'
    elif str(ensemble.__class__) == "<class 'xgboost.sklearn.XGBClassifier'>":
        try:
            from xgboost import XGBClassifier
        except ModuleNotFoundError:
            raise ModuleNotFoundError('If you want to use '
                                      'xgboost.sklearn.XGBClassifier '
                                      'ensembles you should install xgboost '
                                      'library.')
        return 'gbt'
    elif str(ensemble.__class__) == "<class 'lightgbm.sklearn.LGBMClassifier'>":
        try:
            from lightgbm import LGBMClassifier
        except ModuleNotFoundError:
            raise ModuleNotFoundError('If you want to use '
                                      'lightgbm.sklearn.LGBMClassifier '
                                      'ensembles you should install lightgbm '
                                      'library.')
        return 'gbt'
    elif str(
            ensemble.__class__) == "<class 'catboost.core.CatBoostClassifier'>":
        try:
            from catboost import CatBoostClassifier
        except ModuleNotFoundError:
            raise ModuleNotFoundError('If you want to use '
                                      'catboost.core.CatBoostClassifier '
                                      'ensembles you should install catboost '
                                      'library.')
        return 'gbt'
    else:
        raise NotImplementedError


def _statistical_error_estimate(N, e, z_alpha_half):
    """ Computes the statistical correction of the training error for
    estimating the generalization error.

    This function assumes that the errors on a rule (leaf node) follow a
    binomial distribution. Therefore, it computes the statistical correction
    as the upper limit of the normal approximation of a binomial distribution
    of the training error e.

    :param N: number of training records
    :param e: training error
    :param z_alpha_half: standardized value from a standard normal distribution
    :return: a float of the statistical correction of the training error e
    """
    numerator = e + (z_alpha_half ** 2 / (2 * N)) + z_alpha_half * sqrt(
        ((e * (1 - e)) / N) + (z_alpha_half ** 2 / (4 * N ** 2)))
    denominator = 1 + ((z_alpha_half ** 2) / N)
    return numerator / denominator


_PAIR_COUNTS = ('pairs', 'empty_antecedent', 'bad_cache_hits',
                'zero_coverage', 'filtered_coverage', 'filtered_confidence',
                'good_cache_hits', 'rejected_coverage',
                'rejected_confidence', 'rejected_both', 'accepted')


class _StageClock:
    """Wall and CPU seconds elapsed since the previous lap."""

    def __init__(self):
        self._wall = time.perf_counter()
        self._cpu = time.process_time()

    def lap(self):
        wall, cpu = time.perf_counter(), time.process_time()
        out = {'wall': wall - self._wall, 'cpu': cpu - self._cpu}
        self._wall, self._cpu = wall, cpu
        return out


def _exact_condition_key(cond):
    """Process-independent sort key of a Condition (exact threshold)."""
    return (int(cond.att_index), cond.op.__name__, float(cond.value))


def _exact_rule_key(rule):
    """Process-independent sort key of a rule: sorted exact conditions
    and the consequent. Cached on the rule until its antecedent changes."""
    cached = rule.__dict__.get('_exact_key')
    if cached is not None and cached[0] is rule.A:
        return cached[1]
    key = (tuple(sorted(_exact_condition_key(c[1]) for c in rule.A)),
           str(np.ravel(rule.y).tolist()))
    rule._exact_key = (rule.A, key)
    return key


# Estimation-mode presets and validation
_EM_PRESETS = {
    'exact':  {'merge_filter': 'exact',  'merge_score': 'exact',
               'pessimistic':  'exact',  'seq_covering': 'exact'},
    'hybrid': {'merge_filter': 'approx', 'merge_score': 'approx',
               'pessimistic':  'approx', 'seq_covering': 'exact'},
}

_EM_KEYS = ('merge_filter', 'merge_score', 'pessimistic', 'seq_covering')


def _resolve_estimation_mode(estimation_mode):
    """Validate and normalize the ``estimation_mode`` parameter.

    Accepts either a preset string ('exact', 'hybrid'), a dict with all
    four keys, or None (which resolves to 'hybrid'). Returns a dict with
    every key populated. Sequential covering is always exact.
    """
    if estimation_mode is None:
        return dict(_EM_PRESETS['hybrid'])

    if isinstance(estimation_mode, str):
        if estimation_mode not in _EM_PRESETS:
            raise ValueError(
                f"estimation_mode preset must be one of "
                f"{sorted(_EM_PRESETS)}, got {estimation_mode!r}.")
        return dict(_EM_PRESETS[estimation_mode])

    if isinstance(estimation_mode, dict):
        missing = [k for k in _EM_KEYS if k not in estimation_mode]
        extra = [k for k in estimation_mode if k not in _EM_KEYS]
        if missing:
            raise ValueError(
                f"estimation_mode dict is missing keys: {missing}. "
                f"Required keys are {list(_EM_KEYS)}.")
        if extra:
            raise ValueError(
                f"estimation_mode dict has unknown keys: {extra}. "
                f"Required keys are {list(_EM_KEYS)}.")
        out = {}
        for k in _EM_KEYS:
            v = estimation_mode[k]
            if v not in ('exact', 'approx'):
                raise ValueError(
                    f"estimation_mode['{k}'] must be 'exact' or 'approx', "
                    f"got {v!r}.")
            out[k] = v
        if out['seq_covering'] != 'exact':
            raise ValueError("estimation_mode['seq_covering'] must be "
                             "'exact'.")
        return out

    raise TypeError(
        f"estimation_mode must be None, a preset string, or a dict, "
        f"got {type(estimation_mode).__name__}.")


class BaseRuleCOSI(BaseEstimator, metaclass=ABCMeta):
    """ Abstract base class for RuleCOSI estimators."""

    def __init__(self,
                 base_ensemble=None,
                 n_estimators=5,
                 tree_max_depth=3,
                 percent_training=None,
                 early_stop=0,
                 metric='f1',
                 eps=-1e-6,
                 column_names=None,
                 random_state=None,
                 verbose=0):
        self.base_ensemble = base_ensemble
        self.n_estimators = n_estimators
        self.tree_max_depth = tree_max_depth
        self.percent_training = percent_training
        self.early_stop = early_stop
        self.metric = metric
        self.eps = eps
        self.column_names = column_names
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        """ Combine and simplify the decision trees from the base ensemble
        and builds a rule-based classifier using the training set (X,y)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The training input samples.

        y : array-like, shape (n_samples,)
            The target values. An array of int.



        Returns
        -------
        self : object
        """
        pass

    @abstractmethod
    def _validate_and_create_base_ensemble(self):
        """ Validate the parameter of base ensemble and if it is None,
        it set the default ensemble GradientBoostingClassifier.

        """

        pass

    @abstractmethod
    def _remove_opposite_conditions(self, conditions, class_index):
        """ Removes conditions that have disjoint regions and will make a
        rule to be discarded because it would have null coverage.

            This function is used with the trees generated with CatBoost
            algorithm, which are called oblivious trees. This trees share the
            same splits among entire levels. So The rules generated when
            combining tend to create many rules with null coverage, so this
            function helps to avoid this problem and explore better the
            covered feature space combination.

        :param conditions: set of conditions' ids

        :param class_index: predicted class of the rule created with the set of
        conditions

        :return: set of conditions with no opposite conditions
        """

        pass

    @abstractmethod
    def _initialize_sets(self):
        """ Initialize the sets that are going to be used during the
        combination and simplification process This includes the set of good
        combinations G and bad combinations B, but can include other sets
        necessary to the combination process
        """
        pass

    @abstractmethod
    def _add_default_rule(self, ruleset):
        """ Add a default rule at the end of the ruleset depending different
        criteria

        :param ruleset: ruleset R to which the default rule will be added
        """
        pass

    @abstractmethod
    def _combine_rulesets(self, ruleset1, ruleset2):
        """ Combine all the rules belonging to ruleset1 and ruleset2 using
        the procedure described in the paper [ref]

        :param ruleset1: ruleset 1 to be combined

        :param ruleset2: ruleset 2 to be combined

        :return: a new ruleset containing the result of the combination process
        """
        pass

    @abstractmethod
    def _sequential_covering_pruning(self, ruleset):
        """ Reduce the size of the ruleset by removing meaningless rules.

        The function first, compute the heuristic of the ruleset, then it
        sorts it and find the best rule. Then the covered instances are
        removed from the training set and the process is repeated until one
        of three stopping criteria are met: 1. all the records of the
        training set are covered, 2. all the rules on ruleset are used or 3.
        there is no rule that satisfies the coverage and accuracy constraints.

        :param ruleset: ruleset R to be pruned
        :return:
        """
        pass

    @abstractmethod
    def _simplify_rulesets(self, ruleset):
        """Simplifies the ruleset using some loss metric.

        The function simplify the ruleset by iteratively removing conditions
        that minimize the pessimistic error. If all the conditions of a rule
        are removed, then the rule is discarded.

        :param ruleset:
        :return:
        """
        pass

    @abstractmethod
    def _evaluate_combinations(self, simplified_ruleset, combined_rules):
        """ Compare the performance of two rulesets and return the best one

        :param simplified_ruleset: the simplified rules that are carried from
        each iteration cycle :param combined_rules: the combined rules that
        are obtained on each iteration of the combination cycle :return:the
        ruleset with best performance in accordance to the metric parameter
        """
        pass


class RuleCOSIClassifier(ClassifierMixin, BaseRuleCOSI):
    """ Tree ensemble Rule COmbination and SImplification algorithm for
    classification.

    RuleCOSI extracts, combines and simplifies the rules of a tree ensemble
    and constructs a single rule-based model, a decision list, that can be
    used for classification. The decision list is much smaller than the
    ensemble and has a similar classification performance. Binary and
    multiclass problems are supported.

    The class implements three methods. RuleCOSI+ [2]_
    (``estimation_mode='exact'``) combines the rulesets of the trees one by
    one and simplifies the result in each iteration, for bagging and boosting
    ensembles. It replaces the original RuleCOSI [1]_, which was designed for
    boosted trees and imbalanced classification. RCProb [3]_
    (``estimation_mode='hybrid'``) is the probabilistic extension of
    RuleCOSI+. It uses a Naive Bayes approximation in the search and attaches
    a class probability vector to every rule. The fitted ruleset can be drawn
    as a concept lattice with RuleLat [4]_ (:meth:`to_rulelat`).

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:

        - :class:`sklearn.ensemble.RandomForestClassifier`
        - :class:`sklearn.ensemble.BaggingClassifier`
        - :class:`sklearn.ensemble.GradientBoostingClassifier`
        - :class:`xgboost.XGBClassifier`
        - :class:`catboost.CatBoostClassifier`
        - :class:`lightgbm.LGBMClassifier`

        If the estimator is already fitted, then the parameters n_estimators
        and max_depth used for fitting the ensemble are used for the
        combination process. If the estimator is not fitted, then the
        estimator will be first fitted using the provided parameters in the
        RuleCOSI object. Default value is None, which uses a
        :class:`sklearn.ensemble.GradientBoostingClassifier` ensemble.

    n_estimators: int, default=5
        The number of estimators used for fitting the ensemble,
        if it is not already fitted.

    tree_max_depth: int, default=3
        The maximum depth of the individual tree estimators. The maximum
        depth limits the number of nodes in the tree. Tune this parameter
        for best performance; the best value depends on the interaction
        of the input variables.

    cov_threshold: float, default=0.0
        Coverage threshold of a rule to be considered for further combinations.
        (beta in [2]_). The greater the value the more rules are discarded.
        Default value is 0.0, which it only discards rules with null coverage.

    conf_threshold: float, default=0.5
        Confidence or rule accuracy threshold of a rule to be considered for
        further combinations (alpha in [2]_). The greater the value, the
        more rules are discarded. Rules with high confidence are accurate rules.
        Default value is 0.5, which represents rules with higher than random
        guessing accuracy.

    c: float, default=0.25
        Confidence level for estimating the upper bound of the statistical
        correction of the rule error. It is used for the generalization process.

    percent_training: float, default=None
        Percentage of the training used for the combination and simplification
        process. If None, all the training data is used. This is useful when
        the training data is too big because it helps to accelerate the
        simplification process. (experimental)

    early_stop: float, default=0
        This parameter allows the algorithm to stop if a certain amount of
        iterations have passed without improving the metric. The amount is
        obtained from the truncated integer of n_estimators * early_stop.

    metric: string, default='f1'
        Metric that is optimized in the combination process: 'f1' (macro
        F-measure) or 'accuracy'. Other values are treated as 'f1'.

    rule_order: string, default 'supp'
        Defines the way in the rules are ordered on each iteration. 'cov' order
        the rules first by coverage and 'conf' order the rules first by
        confidence or rule accuracy. 'supp' orders the rule by their support.
        This parameter affects the combination process and can be chosen
        conveniently depending on the desired results.

    sort_by_class: bool or list, default None
        Define if the combined rules are ordered by class. If 'None', the rules
        are not forced to be ordered (although in some cases the result will
        be ordered). If 'True', the rules are ordered by class
        lexicographically. If a list is provided, the rules will be ordered by
        class following the order provided by the user. The list should
        contain the actual classes passed in y when calling the fit method.

    estimation_mode: str, dict, or None, default=None
        Controls when rule statistics are computed exactly (via bitset
        operations on the training data) versus approximated via the Naive
        Bayes posterior. Accepts a preset string or a fine-grained dict.

        Preset strings:

        - 'exact':  All toggles set to 'exact' (RuleCOSI+). ``nb_alpha``,
          ``tau`` and ``mix_n0`` only affect the 'mixture' probabilities.
        - 'hybrid': RCProb default. Naive Bayes approximation during rule
          merging and pessimistic-error generalization, exact counting in
          sequential covering.

        Fine-grained dict (all four keys required):

            {'merge_filter':  'exact' | 'approx',
             'merge_score':   'exact' | 'approx',
             'pessimistic':   'exact' | 'approx',
             'seq_covering':  'exact'}

        - merge_filter: early rejection rule used during rule merging.
          'approx' uses an inexpensive upper bound on intersection coverage
          (min(n1, n2) / N) plus the NB posterior confidence; 'exact'
          materializes the intersection bitset and popcounts before
          rejecting. In both cases a candidate whose intersection is empty
          is discarded.
        - merge_score: how surviving merge candidates are scored. 'approx'
          writes the NB posterior into conf and the independence-product
          estimate into cov; 'exact' performs the bitset AND and popcount.
        - pessimistic: how rule statistics are computed inside the
          generalization loop's pessimistic error estimate.
        - seq_covering: sequential covering always uses exact counts on
          the records not yet covered.

    rule_proba: {'ensemble', 'empirical', 'mixture'} or None, default=None
        Probability vector of each rule returned by ``predict_proba``.
        'ensemble' is the RuleCOSI+ vector: the class distribution of the
        source leaf, averaged when two rules are merged. 'empirical' is the
        class frequency of the covered training records. 'mixture' is the
        RCProb mixture of the Naive Bayes estimate and the m-estimate whose
        prior is the ensemble's mean prediction over the covered training
        records (uses nb_alpha, tau and mix_n0). None gives 'ensemble' when
        every estimation_mode toggle is 'exact' and 'mixture' otherwise.
        All three vectors are stored on the fitted rules, so
        ``predict_proba(X, proba_kind=...)`` can return any of them. The
        choice does not change the selected rules.

    nb_alpha: float, default=1.0
        Additive smoothing strength (eta) of the Naive Bayes prior and
        atomic likelihoods.

    tau: float, default=0.0
        Prior strength of the m-estimate in the 'mixture' probabilities.

    mix_n0: float, default=50.0
        Support at which the Naive Bayes estimate and the m-estimate get
        equal weight in the 'mixture' probabilities.

    eps: float, default=1e-6
        Split thresholds with absolute value below eps are set to +/-eps.

    inference_mode: str, default="decision_list"
        Inference strategy used by the fitted ruleset. 'decision_list' fires
        the first matching rule (ordered list semantics). 'aggregate' sums
        the class distributions of all firing rules and predicts the
        normalized argmax (majority-vote-style).

    column_names: array of string, default=None
        Array of strings with the name of the columns in the data. This is
        useful for displaying the name of the features in the generated rules.

    random_state: int, RandomState instance or None, default=None
        Controls the random seed given to the ensembles when trained. RuleCOSI
        does not have any random process, so it affects only the ensemble
        training.

    verbose: int, default=0
        Controls the output of the algorithm during the combination process.
        It can have the following values:

        - 0 is silent
        - 1 output only the main stages of the algorithm
        - 2 output detailed information for each iteration

    Attributes
    ----------
    X_ : ndarray, shape (n_samples, n_features)
        The input passed during :meth:`fit`.

    y_ : ndarray, shape (n_samples,)
        The labels passed during :meth:`fit`.

    classes_ : ndarray, shape (n_classes,)
        The classes seen at :meth:`fit`.

    original_rulesets_ : array of RuleSet, shape (n_estimators,)
        The original rulesets extracted from the base ensemble.

    simplified_ruleset_ : RuleSet
        Combined and simplified ruleset extracted from the base ensemble.

    n_combinations_ : int
        Number of rule-level combinations performed by the algorithm.

    combination_time_ : float
        Time spent for the combination and simplification process

    ensemble_training_time_ : float
        Time spent for the ensemble training. If the ensemble was already
        trained, this is 0.

    rule_proba_time_ : float
        Time spent computing the probability vectors of the final rules.

    search_stats_ : dict
        Counts and timings of the search, JSON-serializable. Keys:

        - 'n_rulesets': number of rulesets extracted from the ensemble.
        - 'n_rules_extracted': number of rules of each extracted ruleset.
        - 'initial': rules of the first ruleset before and after
          generalization.
        - 'iterations': one record per combination step with the
          numbers of rules of both rulesets, the maximum number of pairs
          (their product), the pairs with an empty antecedent, the merged
          antecedents found in the bad set, those with zero coverage,
          those rejected by the approximate merge filter for coverage or
          for confidence (hybrid and approx modes), those found in the good
          set, those rejected for coverage only,
          confidence only or both, the new accepted combinations, the
          duplicated combined rules, the rules after combination,
          sequential covering and generalization, the metric of the
          combined and of the kept ruleset, whether the combined ruleset
          was kept, the sizes of the good and bad sets, and the wall and
          CPU seconds of each stage.
        - 'totals': sums of the counts over the iterations.
        - 'stages': wall and CPU seconds of extraction, initial
          simplification, combination loop, finalization and rule
          probabilities.
        - 'stop_reason': 'completed', 'early_stop' or 'perfect_metric'.
        - 'n_rules_final': rules of the final ruleset, default rule
          included.


    References
    ----------
    .. [1] Obregon, J., Kim, A., & Jung, J.-Y. (2019). RuleCOSI: Combination
           and simplification of production rules from boosted decision trees
           for imbalanced classification. Expert Systems with Applications,
           126, 64-82.
    .. [2] Obregon, J., & Jung, J.-Y. (2023). RuleCOSI+: Rule extraction for
           interpreting classification tree ensembles. Information Fusion,
           89, 355-381.
    .. [3] Obregon, J. (2026). RCProb: Probabilistic rule extraction from
           classification tree ensembles. arXiv preprint arXiv:2604.25304.
    .. [4] Obregon, J., & Jung, J.-Y. (2024). Rule-based visualization of
           faulty process conditions in the die-casting manufacturing.
           Journal of Intelligent Manufacturing, 35(2), 521-537.

    Examples
    --------
    >>> from sklearn.ensemble import GradientBoostingClassifier
    >>> from sklearn.datasets import make_classification
    >>> from rulecosi import RuleCOSIClassifier
    >>> X, y = make_classification(n_samples=1000, n_features=4,
    ...                            n_informative=2, n_redundant=0,
    ...                            random_state=0, shuffle=False)
    >>> clf = RuleCOSIClassifier(base_ensemble=GradientBoostingClassifier(),
    ...                          n_estimators=100, random_state=0)
    >>> clf = clf.fit(X, y)
    >>> clf.predict([[0, 0, 0, 0]])
    array([1])
    >>> clf.predict_proba([[0, 0, 0, 0]]).round(2)
    array([[0.06, 0.94]])
    >>> round(clf.score(X, y), 3)
    0.948

    """

    def __init__(self,
                 base_ensemble=None,
                 n_estimators=5,
                 tree_max_depth=3,
                 cov_threshold=0.0,
                 conf_threshold=0.5,
                 c=0.25,
                 percent_training=None,
                 early_stop=0,
                 metric='f1',
                 rule_order='supp',
                 sort_by_class=None,
                 estimation_mode=None,
                 inference_mode: str = "decision_list",
                 nb_alpha: float = 1.0,
                 tau: float = 0.0,
                 mix_n0: float = 50.0,
                 rule_proba=None,
                 eps=1e-6,
                 column_names=None,
                 random_state=None,
                 verbose=0
                 ):
        super().__init__(base_ensemble=base_ensemble,
                         n_estimators=n_estimators,
                         tree_max_depth=tree_max_depth,
                         percent_training=percent_training,
                         early_stop=early_stop,
                         metric=metric,
                         eps=eps,
                         column_names=column_names,
                         random_state=random_state,
                         verbose=verbose
                         )

        self.cov_threshold = cov_threshold
        self.conf_threshold = conf_threshold
        self.c = c
        self.rule_order = rule_order
        self.sort_by_class = sort_by_class
        self.estimation_mode = estimation_mode
        self.inference_mode = inference_mode
        self.nb_alpha = nb_alpha
        self.tau = tau
        self.mix_n0 = mix_n0
        self.rule_proba = rule_proba

    def fit(self, X, y):
        """ Combine and simplify the decision trees from the base ensemble
        and builds a rule-based classifier using the training set (X,y)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The training input samples.

        y : array-like, shape (n_samples,)
            The target values. An array of int.



        Returns
        -------
        self : object
        """
        self._rule_extractor = None
        self._rule_heuristics = None
        self._base_ens_type = None
        self._weights = None
        self._global_condition_map = None
        self._bad_combinations = None
        self._good_combinations = None
        self._early_stop_cnt = 0
        self.alpha_half_ = None

        self.X_ = None
        self.y_ = None
        self.classes_ = None
        self.original_rulesets_ = None
        self.simplified_ruleset_ = None
        self.combination_time_ = None
        self.n_combinations_ = None
        self.ensemble_training_time_ = None
        self.search_stats_ = None
        self._iter_counts = Counter()

        if self.column_names is None:
            if isinstance(X, pd.DataFrame):
                self.column_names = X.columns
        X, y = check_X_y(X, y)
        self.n_features_in_ = X.shape[1]

        self.classes_ = unique_labels(y)

        self.alpha_half_ = st.norm.ppf(1 - (self.c / 2))

        if self.percent_training is None:
            self.X_ = X
            self.y_ = y
        else:
            x, _, y, _ = train_test_split(X, y,
                                          test_size=(1 - self.percent_training),
                                          shuffle=True, stratify=y,
                                          random_state=self.random_state)
            self.X_ = x
            self.y_ = y

        self._sorting_list = ['cov', 'conf', 'supp']
        self._sorting_list.remove(self.rule_order)
        self._sorting_list.insert(0, self.rule_order)
        self._sorting_list.reverse()
        if self.sort_by_class is not None:
            if isinstance(self.sort_by_class, bool):
                self.sort_by_class = self.classes_.tolist()

        if self.n_estimators is None or self.n_estimators < 2:
            raise ValueError(
                "Parameter n_estimators should be at "
                "least 2 for using the RuleCOSI method.")

        if self.verbose > 0:
            print('Validating original ensemble...')
        try:
            if self.base_ensemble is None:
                self.base_ensemble_ = GradientBoostingClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.tree_max_depth,
                    random_state=self.random_state)
            else:
                self.base_ensemble_ = self.base_ensemble
            self._base_ens_type = _ensemble_type(self.base_ensemble_)
        except NotImplementedError:
            print(
                f'Base ensemble of type {type(self.base_ensemble_).__name__} '
                f'is not supported.')
        try:
            check_is_fitted(self.base_ensemble_)
            self.ensemble_training_time_ = 0
            if self.verbose > 0:
                print(
                    f'{type(self.base_ensemble_).__name__} already trained, '
                    f'ignoring n_estimators and '
                    f'tree_max_depth parameters.')
        except NotFittedError:
            self.base_ensemble_ = self._validate_and_create_base_ensemble()
            if self.verbose > 0:
                print(
                    f'Training {type(self.base_ensemble_).__name__} '
                    f'base ensemble...')
            start_time = time.time()
            self.base_ensemble_.fit(X, y)
            end_time = time.time()
            self.ensemble_training_time_ = end_time - start_time
            if self.verbose > 0:
                print(
                    f'Finish training {type(self.base_ensemble_).__name__} '
                    f'base ensemble'
                    f' in {self.ensemble_training_time_} seconds.')

        start_time = time.time()
        clock = _StageClock()

        self._rule_extractor = RuleExtractorFactory.get_rule_extractor(
            self.base_ensemble_, self.column_names,
            self.classes_, self.X_, self.y_, self.eps, self.inference_mode)
        if self.verbose > 0:
            print(
                f'Extracting rules from {type(self.base_ensemble_).__name__} '
                f'base ensemble...')
        self.original_rulesets_, \
        self._global_condition_map = self._rule_extractor.extract_rules()
        processed_rulesets = copy.deepcopy(self.original_rulesets_)
        stats = {
            'n_rulesets': len(processed_rulesets),
            'n_rules_extracted': [len(rs.rules) for rs in processed_rulesets],
            'stages': {'extraction': clock.lap()},
            'iterations': [],
        }

        self._em = _resolve_estimation_mode(self.estimation_mode)
        if self.rule_proba is None:
            all_exact = all(v == 'exact' for v in self._em.values())
            self.rule_proba_ = 'ensemble' if all_exact else 'mixture'
        elif self.rule_proba in ('ensemble', 'empirical', 'mixture'):
            self.rule_proba_ = self.rule_proba
        else:
            raise ValueError("rule_proba must be None, 'ensemble', "
                             f"'empirical' or 'mixture', got "
                             f"{self.rule_proba!r}.")
        if self.verbose > 0:
            print(f'Estimation mode resolved: {self._em}, '
                  f'rule_proba: {self.rule_proba_}')

        self._rule_heuristics = RuleHeuristicsProb(
            X=self.X_, y=self.y_,
            classes_=self.classes_,
            condition_map=self._global_condition_map,
            cov_threshold=self.cov_threshold,
            conf_threshold=self.conf_threshold,
            nb_alpha=self.nb_alpha,
            tau=self.tau,
            mix_n0=self.mix_n0,
            em_merge_filter=self._em['merge_filter'],
            em_merge_score=self._em['merge_score'],
            em_pessimistic=self._em['pessimistic'],
        )
        if self.verbose > 0:
            print(f'Initializing sets and computing condition map...')
        self._initialize_sets()

        if str(
                self.base_ensemble_.__class__) == \
                "<class 'catboost.core.CatBoostClassifier'>":
            for ruleset in processed_rulesets:
                for rule in ruleset:
                    new_A = self._remove_opposite_conditions(set(rule.A),
                                                             rule.class_index)
                    rule.A = new_A

        for ruleset in processed_rulesets:
            self._rule_heuristics.compute_rule_heuristics(
                ruleset, recompute=True)
        self.simplified_ruleset_ = processed_rulesets[0]

        n_before = len(self.simplified_ruleset_.rules)
        self._simplify_rulesets(
            self.simplified_ruleset_)
        y_pred = self._add_default_rule(self.simplified_ruleset_)
        self.simplified_ruleset_.compute_class_perf_fast(y_pred,
                                                         self.y_,
                                                         self.metric)
        self.simplified_ruleset_.rules.pop()
        stats['initial'] = {
            'n_rules': n_before,
            'n_after_generalization': len(self.simplified_ruleset_.rules),
            'metric': float(self.simplified_ruleset_.metric(self.metric)),
        }
        stats['stages']['initial_simplification'] = clock.lap()
        stop_reason = 'completed'

        self.n_combinations_ = 0

        self._early_stop_cnt = 0
        if self.early_stop > 0:
            early_stop = int(len(processed_rulesets) * self.early_stop)
        else:
            early_stop = len(processed_rulesets)

        if self.verbose > 0:
            print(f'Start combination process...')
            if self.verbose > 1:
                print(
                    f'Iteration {0}, Rule size: '
                    f'{len(self.simplified_ruleset_.rules)}, '
                    f'{self.metric}: '
                    f'{self.simplified_ruleset_.metric(self.metric)}')
        for i in range(1, len(processed_rulesets)):
            n_current = len(self.simplified_ruleset_.rules)
            n_new = len(processed_rulesets[i].rules)
            it = {'iteration': i,
                  'n_rules_current': n_current,
                  'n_rules_new': n_new,
                  'max_pairs': n_current * n_new}
            self._iter_counts = Counter()
            step_clock = _StageClock()
            combined_rules = self._combine_rulesets(self.simplified_ruleset_,
                                                    processed_rulesets[i])
            it.update({k: self._iter_counts[k] for k in _PAIR_COUNTS})
            it['n_rules_combined'] = len(combined_rules.rules)
            it['n_duplicates'] = (self._iter_counts['good_cache_hits']
                                  + self._iter_counts['accepted']
                                  - len(combined_rules.rules))
            it['time_combine'] = step_clock.lap()

            if self.verbose > 1:
                print(f'Iteration{i}:')
                print(
                    f'\tCombined rules size: {len(combined_rules.rules)} rules')
            self._sequential_covering_pruning(combined_rules)
            it['n_after_seq_covering'] = len(combined_rules.rules)
            it['time_seq_covering'] = step_clock.lap()
            if self.verbose > 1:
                print(
                    f'\tSequential covering pruned rules size: '
                    f'{len(combined_rules.rules)} rules')

            self._simplify_rulesets(combined_rules)
            it['n_after_generalization'] = len(combined_rules.rules)
            it['time_generalization'] = step_clock.lap()
            it['good_set_size'] = len(self._good_combinations)
            it['bad_set_size'] = len(self._bad_combinations)
            if self.verbose > 1:
                print(
                    f'\tSimplified rules size: '
                    f'{len(combined_rules.rules)} rules')

            if len(combined_rules.rules) == 0:
                it.update(skipped=True, metric_combined=None,
                          metric_kept=float(
                              self.simplified_ruleset_.metric(self.metric)),
                          combined_kept=False, time_evaluation=None)
                stats['iterations'].append(it)
                if self.verbose > 1:
                    print(f'\tCombined rules are empty, skipping iteration.')
                continue

            self.simplified_ruleset_, best_ruleset = self._evaluate_combinations(
                self.simplified_ruleset_, combined_rules)
            it.update(skipped=False,
                      metric_combined=float(combined_rules.metric(self.metric)),
                      metric_kept=float(
                          self.simplified_ruleset_.metric(self.metric)),
                      combined_kept=(best_ruleset == 'comb'),
                      time_evaluation=step_clock.lap())
            stats['iterations'].append(it)

            if self._early_stop_cnt >= early_stop:
                stop_reason = 'early_stop'
                break
            if self.simplified_ruleset_.metric() == 1:
                stop_reason = 'perfect_metric'
                break
        stats['stages']['combination_loop'] = clock.lap()

        self.simplified_ruleset_.rules[:] = [rule for rule in
                                             self.simplified_ruleset_.rules
                                             if rule.cov > 0]
        if self.verbose > 0:
            print(f'Finish combination process, adding default rule...')

        _ = self._add_default_rule(self.simplified_ruleset_)
        self.simplified_ruleset_.prune_condition_map()
        end_time = time.time()
        self.combination_time_ = end_time - start_time
        stats['stages']['finalization'] = clock.lap()

        start_time = time.time()
        self._attach_rule_probabilities()
        self.rule_proba_time_ = time.time() - start_time
        stats['stages']['rule_proba'] = clock.lap()

        stats['totals'] = {
            k: int(sum(it[k] for it in stats['iterations']))
            for k in _PAIR_COUNTS + ('n_duplicates',)}
        stats['stop_reason'] = stop_reason
        stats['n_rules_final'] = len(self.simplified_ruleset_.rules)
        self.search_stats_ = stats
        if self.verbose > 0:
            print(
                f'R size: {len(self.simplified_ruleset_.rules)}, {self.metric}:'
                f' {self.simplified_ruleset_.metric(self.metric)}')

        return self

    def _attach_rule_probabilities(self):
        """ Store the 'ensemble', 'empirical' and 'mixture' probability
        vectors of every final rule in ``rule.proba_`` and set its
        ``class_dist`` to the one selected by ``rule_proba``. All vectors are
        floored at eps and renormalized. The default rule keeps the class
        distribution of the uncovered training records for every kind."""
        floor = self._rule_heuristics.eps

        def _floor(v):
            v = np.clip(np.asarray(v, dtype=float), floor, 1.0)
            return v / v.sum()

        # prior of the m-estimate: the ensemble's mean prediction over the
        # training records covered by the rule
        ens_proba = np.asarray(self.base_ensemble_.predict_proba(self.X_),
                               dtype=float)
        for rule in self.simplified_ruleset_.rules:
            if len(rule.A) == 0:
                rule.class_dist = _floor(rule.class_dist)
                continue
            _, covered = rule.predict(self.X_)
            q_r = ens_proba[covered].mean(axis=0) if covered.any() else None
            rule.local_class_dist = q_r
            probas, _ = self._rule_heuristics.rule_probabilities(rule, q_r=q_r)
            for kind in ('ensemble', 'empirical', 'mixture'):
                if kind in probas:
                    rule.proba_[kind] = _floor(probas[kind])
            rule.class_dist = rule.proba_[self.rule_proba_]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def predict(self, X):
        """ Predict classes for X.

        The predicted class of an input sample. The prediction use the
        simplified ruleset and evaluate the rules one by one. When a rule
        covers a sample, the head of the rule is returned as predicted class.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : ndarray, shape (n_samples,)
            The predicted class. The class with the highest value in the class
            distribution of the fired rule.
        """
        check_is_fitted(self)

        X = check_array(X)
        if self.X_.shape[1] != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but RuleCOSIClassifier is "
                f"expecting {self.X_.shape[1]} features as input.")

        return self.simplified_ruleset_.predict(X)

    def predict_proba(self, X, proba_kind=None):
        """Predict class probabilities for X.

        The predicted class probabilities of an input sample is obtained from
        the class distribution of the fired rule.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input samples.

        proba_kind : None, 'ensemble', 'empirical' or 'mixture'
            Rule probability vector to use. None uses the vector selected by
            ``rule_proba`` at fit time. The default rule always returns the
            class distribution of the training records left uncovered.

        Returns
        -------
        p : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples. The order of
            outputs is the same of that of the :term:`classes_` attribute.
        """
        check_is_fitted(self)

        X = check_array(X)
        if self.X_.shape[1] != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but RuleCOSIClassifier is "
                f"expecting {self.X_.shape[1]} features as input.")
        return self.simplified_ruleset_.predict_proba(X, proba_kind=proba_kind)

    def _initialize_sets(self):
        """ Initialize the sets that are going to be used during the
        combination and simplification process This includes the set of good
        combinations G and bad combinations B. It also includes the bitsets
        for the training data as well as the bitsets for each of the conditions
        """
        self._bad_combinations = set()
        self._good_combinations = dict()
        self._rule_heuristics.initialize_sets()

    def _validate_and_create_base_ensemble(self):
        """ Validate the parameter of base ensemble and if it is None,
        it set the default ensemble GradientBoostingClassifier.

        """

        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be greater than zero, "
                             "got {0}.".format(self.n_estimators))
        if self.base_ensemble is None:
            if is_classifier(self):
                self.base_ensemble_ = GradientBoostingClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.tree_max_depth,
                    random_state=self.random_state)
            elif is_regressor(self):
                self.base_ensemble_ = GradientBoostingRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.tree_max_depth,
                    random_state=self.random_state)
            else:
                raise ValueError(
                    "You should choose an original classifier/regressor "
                    "ensemble to use RuleCOSI method.")
        self.base_ensemble_.n_estimators = self.n_estimators
        if str(
                self.base_ensemble_.__class__) == \
                "<class 'catboost.core.CatBoostClassifier'>":
            self.base_ensemble_.set_params(n_estimators=self.n_estimators,
                                           depth=self.tree_max_depth)
        elif isinstance(self.base_ensemble_, BaggingClassifier):
            if is_classifier(self):
                self.base_ensemble_.base_estimator = DecisionTreeClassifier(
                    max_depth=self.tree_max_depth,
                    random_state=self.random_state)
            else:
                self.base_ensemble_.base_estimator = DecisionTreeRegressor(
                    max_depth=self.tree_max_depth,
                    random_state=self.random_state)
        else:
            self.base_ensemble_.max_depth = self.tree_max_depth
        return clone(self.base_ensemble_)

    def _remove_opposite_conditions(self, conditions, class_index):
        """ Removes conditions that have disjoint regions and will make a
        rule to be discarded because it would have null coverage.

            This function is used with the trees generated with CatBoost
            algorithm, which are called oblivious trees. This trees share the
            same splits among entire levels. So The rules generated when
            combining tend to create many rules with null coverage, so this
            function helps to avoid this problem and explore better the
            covered feature space combination.

        :param conditions: set of conditions' ids

        :param class_index: predicted class of the rule created with the set of
        conditions

        :return: set of conditions with no opposite conditions
        """

        att_op_list = [[cond[1].att_index,
                        cond[1].op.__name__, cond[0]]
                       for cond in conditions]

        att_op_list = np.array(att_op_list, dtype=object)
        att_op_list = att_op_list[att_op_list[:, 0].argsort()]

        # conditions on the same attribute with opposite operators
        # (e.g. att1 >= 5 and att1 < 5): keep the one with the highest support
        dict_opp_cond = {
            i[0]: att_op_list[(att_op_list == i[0]).nonzero()[0]][:, 2]
            for i in att_op_list}
        gen_opp_cond = ((att, conds) for (att, conds) in dict_opp_cond.items()
                        if len(conds) > 1)
        for (_, conds) in gen_opp_cond:
            list_conds = [(int(id_),
                           self._rule_heuristics.get_conditions_heuristics(
                               {(int(id_),
                                 self._global_condition_map[int(id_)])})[0][
                               'supp'][class_index])
                          for id_
                          in conds]
            best_condition = max(list_conds, key=lambda item: item[1])
            list_conds.remove(best_condition)
            [conditions.remove((cond[0], self._global_condition_map[cond[0]]))
             for cond in list_conds]
        return frozenset(conditions)

    def _sort_ruleset(self, ruleset):
        """ Sort the ruleset in place according to the rule_order parameter.

        :param ruleset: ruleset to be ordered
        """
        if len(ruleset.rules) == 0:
            return

        # the rule string rounds thresholds; ties are broken on exact values
        ruleset.rules.sort(key=lambda rule: (-1 * len(rule.A), rule.str,
                                             _exact_rule_key(rule)))
        for attr in self._sorting_list:
            ruleset.rules.sort(key=attrgetter(attr), reverse=True)

        if self.sort_by_class is not None:
            ruleset.rules.sort(key=lambda rule: self.sort_by_class.index(rule.y.item()))

    def _combine_rulesets(self, ruleset1, ruleset2):
        """ Combine all the rules belonging to ruleset1 and ruleset2 using
        the procedure described in the paper [ref]

        Main guiding procedure for combining rulesets for classification,
        make a combination of each of the class with itself and all the other
        classes

        :param ruleset1: First ruleset to be combined

        :param ruleset2: Second ruleset to be combiuned

        :return: ruleset containing the combination of ruleset1 and ruleset 2
        """
        combined_rules = set()
        for class_one in self.classes_:
            for class_two in self.classes_:
                s_ruleset1 = [rule1 for rule1 in ruleset1 if
                              (rule1.y == [class_one])]
                s_ruleset2 = [rule2 for rule2 in ruleset2 if
                              (rule2.y == [class_two])]
                combined_rules.update(
                    self._combine_sliced_rulesets(s_ruleset1, s_ruleset2))
        combined_rules = RuleSet(list(combined_rules),
                                 self._global_condition_map,
                                 classes=self.classes_,inference_mode=self.inference_mode)
        self._sort_ruleset(combined_rules)


        return combined_rules

    def _combine_sliced_rulesets(self, s_ruleset1, s_ruleset2):
        """ Actual combination procedure between to class-sliced rulesets

        :param s_ruleset1: sliced ruleset 1 according to a class

        :param s_ruleset2: sliced ruleset according to a class

        :return: a set of rules containing the combined rules of s_ruleset1 and
         s_ruleset2
        """
        combined_rules = set()
        counts = self._iter_counts
        counts['pairs'] += len(s_ruleset1) * len(s_ruleset2)

        for r1 in s_ruleset1:
            for r2 in s_ruleset2:
                if len(r1.A) == 0 or len(r2.A) == 0:
                    counts['empty_antecedent'] += 1
                    continue

                # merge and simplify the antecedents
                merged_A = self._simplify_conditions(set(r1.A.union(r2.A)))

                if merged_A in self._bad_combinations:
                    counts['bad_cache_hits'] += 1
                    continue

                heuristics_dict = self._rule_heuristics.combine_heuristics(
                    r1.heuristics_dict,
                    r2.heuristics_dict,
                    cov_threshold=self.cov_threshold,
                    conf_threshold=self.conf_threshold,
                    cond_ids=frozenset(int(c[0]) for c in merged_A),
                )

                if heuristics_dict['cov'] == 0:
                    reason = heuristics_dict.get('rejected_by')
                    counts['zero_coverage' if reason is None
                           else 'filtered_' + reason] += 1
                    self._bad_combinations.add(merged_A)
                    continue

                self.n_combinations_ += 1

                weight = None

                if self._weights is None:
                    ens_class_dist = (
                        (np.asarray(r1.ens_class_dist, dtype=float)
                         + np.asarray(r2.ens_class_dist, dtype=float)) / 2
                    ).reshape((len(self.classes_),))
                else:
                    ens_class_dist = np.average(
                        [r1.ens_class_dist, r2.ens_class_dist],
                        axis=0,
                        weights=[r1.weight,
                                 r2.weight]).reshape(
                        (len(self.classes_),))
                    weight = (r1.weight + r2.weight) / 2
                logit_score = 0

                class_dist = ens_class_dist

                y_class_index = np.argmax(class_dist).item()
                y = np.array([self.classes_[y_class_index]])

                new_rule = Rule(merged_A,
                                class_dist=class_dist,
                                ens_class_dist=ens_class_dist,
                                logit_score=logit_score, y=y,
                                y_class_index=y_class_index,
                                classes=self.classes_, weight=weight)

                if new_rule in self._good_combinations:
                    counts['good_cache_hits'] += 1
                    new_rule.set_heuristics(self._good_combinations[new_rule])
                    combined_rules.add(new_rule)
                    continue

                new_rule.set_heuristics(heuristics_dict)
                conf_ok = new_rule.conf > self.conf_threshold
                cov_ok = new_rule.cov > self.cov_threshold
                if conf_ok and cov_ok:
                    counts['accepted'] += 1
                    combined_rules.add(new_rule)
                    self._good_combinations[new_rule] = heuristics_dict
                else:
                    if not cov_ok and not conf_ok:
                        counts['rejected_both'] += 1
                    elif not cov_ok:
                        counts['rejected_coverage'] += 1
                    else:
                        counts['rejected_confidence'] += 1
                    self._bad_combinations.add(merged_A)

        return combined_rules

    def _simplify_conditions(self, conditions):
        """ Remove redundant conditions of a single rule.

        Redundant conditions are conditions with the same attribute and same
        operator but different value.

        For example: (att1 > 5) ^ (att1 > 10). In this case we keep the
        second one because it contains the first one

        :param conditions: set of conditions' ids

        :return: return the set of conditions with no redundancy
        """
        cond_map = self._global_condition_map
        # group the condition ids by (attribute index, operator)
        groups = {}
        for cond_id, cond in conditions:
            key = (cond.att_index, cond.op.__name__)
            groups.setdefault(key, []).append(cond_id)
        if len(groups) == len(conditions):
            return frozenset(conditions)

        for (_att_index, op_name), cond_ids in groups.items():
            if len(cond_ids) < 2:
                continue
            list_conds = {cond_map[int(id_)] for id_ in cond_ids}
            # keep the tightest bound
            if op_name in ['lt', 'le']:
                edge_condition = min(list_conds, key=lambda item: item.value)
            elif op_name in ['gt', 'ge']:
                edge_condition = max(list_conds, key=lambda item: item.value)
            else:
                continue
            list_conds.discard(edge_condition)
            for cond in list_conds:
                conditions.discard((hash(cond), cond))

        return frozenset(conditions)


    def _sequential_covering_pruning(self, ruleset):
        """Reduce the size of the ruleset by removing meaningless rules.

        The function first, compute the heuristic of the ruleset, then it
        sorts it and find the best rule. Then the covered instances are
        removed from the training set and the process is repeated until one
        of three stopping criteria are met: 1. all the records of the
        training set are covered, 2. all the rules on ruleset are used or 3.
        there is no rule that satisfies the coverage and accuracy constraints.


        :param ruleset: ruleset R to be pruned
        :return:
        """
        rh = self._rule_heuristics
        return_ruleset = []
        prev_not_cov = None
        not_cov_samples = rh.ones
        found_rule = True
        while len(
                ruleset.rules) > 0 and \
                rh.bitarray_.get_number_ones(not_cov_samples) > 0 \
                and found_rule:

            if prev_not_cov is None:
                rh.compute_rule_heuristics(ruleset, not_cov_samples)
            else:
                # only rules covering a record removed in the last round
                # can change
                newly_covered = prev_not_cov & ~not_cov_samples
                for rule in ruleset.rules:
                    if rh.bitarray_.get_number_ones(
                            rule.heuristics_dict['cov_set'][-1]
                            & newly_covered):
                        rh.set_rule_heuristics(rule, not_cov_samples)
            prev_not_cov = not_cov_samples
            # coverage only shrinks: a rule at or below the threshold can
            # never be selected
            ruleset.rules[:] = [rule for rule in ruleset.rules
                                if rule.cov > self.cov_threshold]
            if not ruleset.rules:
                break
            self._sort_ruleset(ruleset)
            found_rule = False
            for rule in ruleset:
                result, \
                not_cov_samples = self._rule_heuristics.rule_is_accurate(
                    rule,
                    not_cov_samples=not_cov_samples)
                if result:
                    return_ruleset.append(rule)
                    ruleset.rules.remove(rule)
                    found_rule = True
                    break
        ruleset.rules[:] = return_ruleset

    def _simplify_rulesets(self, ruleset):
        """Simplifies the ruleset inplace using the pessimist error.

        The function simplify the ruleset by iteratively removing conditions
        that minimize the pessimistic error. If all the conditions of a rule
        are removed, then the rule is discarded.

        :param ruleset:
        """
        for rule in ruleset:
            rule.A = self._simplify_conditions(set(rule.A))
            rule.update_string_representation()
            base_line_error = self._compute_pessimistic_error(rule.A,
                                                              rule.class_index)


            min_error = 0
            while min_error <= base_line_error and len(rule.A) > 0 \
                    and base_line_error > 0:
                errors = [(cond,
                           self._compute_pessimistic_error(
                               rule.A.difference({cond}), rule.class_index),
                           cond[1].str)
                          for cond
                          in rule.A]

                min_error_tup = min(errors, key=lambda tup: (
                    tup[1], tup[2], _exact_condition_key(tup[0][1])))

                min_error = min_error_tup[1]
                if min_error <= base_line_error:
                    base_line_error = min_error
                    min_error = 0
                    rule_conds = set(rule.A)
                    rule_conds.remove(min_error_tup[0])
                    rule.A = frozenset(rule_conds)
                    rule.update_string_representation()

        self._rule_heuristics.compute_rule_heuristics(ruleset, recompute=True)

        ruleset.rules[:] = [rule for rule in ruleset
                            if 0 < len(rule.A)
                            and rule.cov > self.cov_threshold
                            and rule.conf > self.conf_threshold
                            ]

        self._rule_heuristics.compute_rule_heuristics(ruleset,
                                                      sequential_covering=True)
        self._sort_ruleset(ruleset)




    def _compute_pessimistic_error(self, conditions, class_index,
                                   not_cov_samples=None):
        """ Computes a statistical correction to the training error to
        estimate the generalization error of one rule.

        This function assumes that the errors on the rule follow a binomial
        distribution. Therefore, it computes the statistical correction as
        the upper limit of the normal approximation of a binomial
        distribution of the training error e.

        :param conditions: set of conditions' ids

        :param class_index: predicted class index of the rule

        :return: the statistical correction of the training error of that
        rule (between 0 and 100)
        """

        if len(conditions) == 0:
            e = (self.X_.shape[
                     0] - self._rule_heuristics.bitarray_.get_number_ones(
                self._rule_heuristics.training_bit_sets[
                    class_index])) / self.X_.shape[0]
            return 100 * _statistical_error_estimate(self.X_.shape[0], e,
                                                     self.alpha_half_)

        if self._em['pessimistic'] == 'approx' and hasattr(
                self._rule_heuristics, "estimate_conditions_heuristics"):
            heuristics_dict = self._rule_heuristics.estimate_conditions_heuristics(
                conditions, not_cov_mask=not_cov_samples
            )
        else:
            heuristics_dict, _ = self._rule_heuristics.get_conditions_heuristics(
                conditions, not_cov_mask=not_cov_samples
            )
        total_instances = heuristics_dict['cov_count']
        accurate_instances = heuristics_dict['class_cov_count'][class_index]
        error_instances = total_instances - accurate_instances

        if total_instances == 0:
            return 0
        else:
            e = error_instances / total_instances

        return 100 * _statistical_error_estimate(total_instances, e,
                                                 self.alpha_half_)

    def _training_predictions(self, ruleset):
        """ Decision-list predictions on the training set and the mask of
        covered records, read from the rules' coverage bitsets; equivalent to
        ``ruleset._predict(self.X_)``. If a rule has no stored coverage
        bitset, the rules are evaluated on the data instead.
        """
        rh = self._rule_heuristics
        if any(rule.heuristics_dict is None
               or rule.heuristics_dict.get('cov_set') is None
               for rule in ruleset.rules):
            return ruleset._predict(self.X_)
        n = self.X_.shape[0]
        prediction = np.zeros((n, ruleset.y_shape), dtype=ruleset.class_type)
        remaining = rh.ones
        for rule in ruleset.rules:
            newly = rule.heuristics_dict['cov_set'][-1] & remaining
            if rh.bitarray_.get_number_ones(newly) == 0:
                continue
            prediction[rh.bitarray_.get_bool_array(newly)] = rule.y
            remaining = remaining & ~newly
        return prediction, ~rh.bitarray_.get_bool_array(remaining)

    def _add_default_rule(self, ruleset):
        """ Add a default rule at the end of the ruleset depending different
        criteria

        :param ruleset: ruleset R to which the default rule will be added
        """

        predictions, covered_instances = self._training_predictions(ruleset)
        not_cov_samples = ~covered_instances

        all_covered = False
        if not_cov_samples.sum() == 0:
            uncovered_dist = np.array(
                [self._rule_heuristics.bitarray_.get_number_ones(
                    self._rule_heuristics.training_bit_sets[i]) for i in
                    range(len(self.classes_))])
            all_covered = True
        else:
            uncovered_labels = self.y_[not_cov_samples]
            uncovered_dist = np.array(
                [(uncovered_labels == class_).sum() for class_ in
                 self.classes_])

        default_class_idx = np.argmax(uncovered_dist)
        predictions[not_cov_samples] = self.classes_[default_class_idx]
        default_rule = Rule({},
                            class_dist=uncovered_dist / uncovered_dist.sum(),
                            y=np.array([self.classes_[default_class_idx]]),
                            y_class_index=default_class_idx,
                            classes=self.classes_, n_samples=uncovered_dist)
        if not all_covered:
            default_rule.cov = not_cov_samples.sum() / self.X_.shape[0]
            default_rule.conf = uncovered_dist[
                                    default_class_idx] / not_cov_samples.sum()
            default_rule.supp = uncovered_dist[default_class_idx] / \
                                self.X_.shape[0]
        ruleset.rules.append(default_rule)

        return predictions

    def _evaluate_combinations(self, simplified_ruleset, combined_rules):
        """ Compare the performance of two rulesets and return the best one

        :param simplified_ruleset: the simplified rules that are carried from
        each iteration cycle

        :param combined_rules: the combined rules that are obtained on each
        iteration of the combination cycle

        :return:the ruleset with best performance in accordance to the metric
        parameter
        """
        y_pred = self._add_default_rule(combined_rules)

        combined_rules.compute_class_perf_fast(y_pred, self.y_,
                                               self.metric)

        combined_rules.rules.pop()

        if combined_rules.metric(self.metric) > simplified_ruleset.metric(
                self.metric):
            self._early_stop_cnt = 0
            if self.verbose > 1:
                print(
                    f'\tBest {self.metric}, Combined rules: '
                    f'{combined_rules.metric(self.metric)}')
            return combined_rules, 'comb'
        else:
            self._early_stop_cnt += 1
            if self.verbose > 1:
                print(
                    f'\tBest {self.metric}, Previous combined rules: '
                    f'{simplified_ruleset.metric(self.metric)}')
            return simplified_ruleset, 'simp'

    def to_rulelat(self, class_of_interest=None, config=None):
        """Return the RuleLat graph of the fitted ruleset (a Graphviz
        graph). See :func:`rulecosi.build_rulelat` for the parameters."""
        check_is_fitted(self)
        from .rulelat import render_rulelat
        return render_rulelat(
            estimator=self,
            class_of_interest=class_of_interest,
            config=config
        )

    def save_rulelat(self, filepath, class_of_interest=None, config=None, cleanup=True, format=None):
        """Write the RuleLat graph of the fitted ruleset to ``filepath`` and
        return the path. See :func:`rulecosi.save_rulelat`."""
        check_is_fitted(self)
        from .rulelat import save_rulelat as _save_rulelat_file
        return _save_rulelat_file(
            estimator=self,
            filepath=filepath,
            class_of_interest=class_of_interest,
            config=config,
            cleanup=cleanup,
            format=format
        )

    def save_rulelat_many(self, filepath, formats=("png", "pdf", "svg"),
                          class_of_interest=None, config=None, cleanup=True):
        """Write the RuleLat graph in several formats and return a
        dictionary with the path of each format."""
        check_is_fitted(self)
        from .rulelat import save_rulelat as _save_rulelat_file
        output_paths = {}
        for fmt in formats:
            output_paths[fmt] = _save_rulelat_file(
                estimator=self,
                filepath=filepath,
                class_of_interest=class_of_interest,
                config=config,
                cleanup=cleanup,
                format=fmt
            )
        return output_paths
