""" This module contains the functions used for extracting the rules for
different type of base ensembles.

The module structure is the following:

- The `BaseRuleExtractor` base class implements a common ``get_base_ruleset``
  and ``recursive_extraction``  method for all the extractors in the module.

    - :class:`rule_extraction.DecisionTreeRuleExtractor` implements rule
        extraction from a single decision tree

    - :class:`rule_extraction.ClassifierRuleExtractor` implements rule
        extraction from a classifier Ensembles such as Bagging and
        Random Forests

    - :class:`rule_extraction.GBMClassifierRuleExtractor` implements rule
        extraction from sklearn GBM classifier and works as base class for the
        other GBM implementations

        - :class:`rule_extraction.XGBClassifierExtractor` implements rule
            extraction from XGBoost classifiers

        - :class:`rule_extraction.LGBMClassifierExtractor` implements rule
            extraction from Light GBM classifiers

        - :class:`rule_extraction.CatBoostClassifierExtractor` implements rule
            extraction from CatBoost classifiers


"""

import json
import copy
import operator
from os import path
from abc import ABCMeta
from abc import abstractmethod

import numpy as np
from tempfile import TemporaryDirectory
from math import copysign

from scipy.special import expit, softmax
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from .helpers import count_keys
from .rules import RuleSet, Condition, Rule


class BaseRuleExtractor(metaclass=ABCMeta):
    """ Base abstract class for a rule extractor from tree ensembles

    """

    def __init__(self, _ensemble, _column_names, classes_, X, y,
                 eps, inference_mode="decision_list"):
        self._column_names = _column_names
        self.classes_ = classes_
        self._ensemble = _ensemble
        self.X = X
        self.y = y
        self.eps = eps
        _, counts = np.unique(self.y, return_counts=True)
        self.class_ratio = counts.min() / counts.max()
        self.inference_mode = inference_mode

    def get_tree_dict(self, base_tree, n_nodes=0):
        """ Create a dictionary with the information inside the base_tree

        :param base_tree: :class: `sklearn.tree.Tree` object which is an array
            representation of a tree

        :param n_nodes: number of nodes in the tree

        :return: a dictionary containing the information of the base_tree
        """
        return {'children_left': base_tree.tree_.children_left,
                'children_right': base_tree.tree_.children_right,
                'feature': base_tree.tree_.feature,
                'threshold': base_tree.tree_.threshold,
                'value': base_tree.tree_.value,
                'n_samples': base_tree.tree_.weighted_n_node_samples,
                'n_nodes': base_tree.tree_.node_count}

    @abstractmethod
    def create_new_rule(self, node_index, tree_dict, condition_set=None,
                        logit_score=None, weights=None,
                        tree_index=None, class_index=None):
        """ Creates a new rule with all the information in the parameters

        :param node_index: the index of the leaf node

        :param tree_dict: a dictionary containing  the information of the
            base_tree (arrays on:class: `sklearn.tree.Tree` class

        :param condition_set: set of :class:`rulecosi.rule.Condition` objects
            of the new rule

        :param logit_score: logit_score of the rule (only applies for Gradient
            Boosting Trees)

        :param weights: weight of the new rule

        :param tree_index: index of the tree inside the ensemble

        :param class_index: index of the class that this rule predicts

        :return: a :class:`rulecosi.rules.Rule` object
        """

    @abstractmethod
    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """

    def get_base_ruleset(self, tree_dict, class_index=None, condition_map=None,
                         tree_index=None):
        """

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        :param class_index: Right now is not used but it will be used
        when multiclass is supported

        :param condition_map: dictionary of <condition_id, Condition>,
        default=None. Dictionary of Conditions extracted from all the
        ensembles.condition_id is an integer uniquely identifying the Condition.

        :param tree_index: index of the tree in the ensemble

        :return:   a :class:`rulecosi.rules.RuleSet' object
        """

        if condition_map is None:
            condition_map = dict()

        extracted_rules = self.recursive_extraction(tree_dict, tree_index,
                                                    class_index=class_index,
                                                    node_index=0,
                                                    condition_map=condition_map,
                                                    condition_set=set())
        return RuleSet(extracted_rules, condition_map, classes=self.classes_, inference_mode=self.inference_mode)

    def recursive_extraction(self, tree_dict, tree_index=0, class_index=None,
                             node_index=0,
                             condition_map=None, condition_set=None):
        """ Recursive function for extracting a ruleset from a tree

        :param class_index: class index for which this tree predicts to
        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        :param tree_index: index of the tree in the ensemble

        :param node_index: the index of the leaf node

        :param condition_map: condition_map: dictionary of <condition_id,
        Condition>, default=None Dictionary of Conditions extracted from all
        the ensembles. condition_id is an integer uniquely identifying the
        Condition.

        :param condition_set:  set of :class:`rulecosi.rule.Condition` objects

        :return: array of :class:`rulecosi.rules.Rule` objects
        """
        if condition_map is None:
            condition_map = dict()
        if condition_set is None:
            condition_set = set()
        rules = []
        children_left = tree_dict['children_left']
        children_right = tree_dict['children_right']
        feature = tree_dict['feature']
        threshold = tree_dict['threshold']

        if children_left[node_index] == children_right[node_index]:
            weights = None
            logit_score = None
            new_rule = self.create_new_rule(node_index, tree_dict,
                                            condition_set, logit_score, weights,
                                            tree_index, class_index=class_index)
            rules.append(new_rule)
        else:
            att_name = None
            if self._column_names is not None:
                att_name = self._column_names[feature[node_index]]
            condition_set_left = copy.copy(condition_set)
            op_left, op_right = self.get_split_operators()

            # avoid thresholds of -0.0 and of near-zero magnitude
            split_value = threshold[node_index]
            if abs(split_value) < self.eps:
                split_value = copysign(self.eps, split_value)
            new_condition_left = Condition(feature[node_index], op_left,
                                           split_value,
                                           att_name)
            condition_map[hash(new_condition_left)] = new_condition_left
            condition_set_left.add(
                (hash(new_condition_left), new_condition_left))
            left_rules = self.recursive_extraction(tree_dict, tree_index,
                                                   node_index=children_left[
                                                       node_index],
                                                   class_index=class_index,
                                                   condition_set=condition_set_left,
                                                   condition_map=condition_map)
            rules = rules + left_rules

            condition_set_right = copy.copy(condition_set)
            new_condition_right = Condition(feature[node_index], op_right,
                                             split_value,
                                            att_name)
            condition_map[hash(new_condition_right)] = new_condition_right
            condition_set_right.add(
                (hash(new_condition_right), new_condition_right))
            right_rules = self.recursive_extraction(tree_dict, tree_index,
                                                    class_index=class_index,
                                                    node_index=children_right[
                                                        node_index],
                                                    condition_set=condition_set_right,
                                                    condition_map=condition_map)
            rules = rules + right_rules
        return rules

    def get_split_operators(self):
        """ Return the operator applied for the left and right branches of
        the tree. This function is needed because different implementations
        of trees use different operators for the children nodes.

        :return: a tuple containing the left and right operator used for
        creating conditions
        """
        op_left = operator.le
        op_right = operator.gt
        return op_left, op_right


class DecisionTreeRuleExtractor(BaseRuleExtractor):
    """ Rule extraction of a single decision tree classifier

    Parameters
    ----------
    base_ensemble: Parameter kept just for compatibility with the other classes

    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """

        global_condition_map = dict()
        original_ruleset = self.get_base_ruleset(
            self.get_tree_dict(self._ensemble))
        global_condition_map.update(original_ruleset.condition_map)
        return original_ruleset, global_condition_map

    def create_new_rule(self, node_index, tree_dict, condition_set=None,
                        logit_score=None, weights=None,
                        tree_index=None, class_index=None):
        """ Creates a new rule with all the information in the parameters


        :param node_index: the index of the leaf node

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        :param condition_set: set of :class:`rulecosi.rule.Condition` objects
        of the new rule

        :param logit_score: logit_score of the rule (only applies for
        Gradient Boosting Trees)

        :param weights: weight of the new rule

        :param tree_index: index of the tree inside the ensemble

        :param class_index: index of the class that this rule predicts

        :return: a :class:`rulecosi.rules.Rule` object
        """
        if condition_set is None:
            condition_set = {}
        value = tree_dict['value']
        n_samples = tree_dict['n_samples']

        if weights is not None:
            weight = weights[tree_index]
        else:
            weight = None
        class_dist = (value[node_index] / value[node_index].sum()).reshape(
            (len(self.classes_),))
        y_class_index = np.argmax(class_dist)
        y = np.array([self.classes_[y_class_index]])

        return Rule(frozenset(condition_set), class_dist=class_dist,
                    ens_class_dist=class_dist,
                    local_class_dist=class_dist,
                    logit_score=logit_score, y=y,
                    y_class_index=y_class_index,
                    n_samples=n_samples[node_index], classes=self.classes_,
                    weight=weight)


def get_class_dist(raw_to_proba):
    return np.array([1 - raw_to_proba.item(), raw_to_proba.item()])


class ClassifierRuleExtractor(BaseRuleExtractor):
    """ Rule extraction of a tree ensemble classifier such as Bagging or
    Random Forest

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:
        - :class:`sklearn.ensemble.RandomForestClassifier`
        - :class:`sklearn.ensemble.BaggingClassifier`


    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """
        rulesets = []
        global_condition_map = dict()

        for base_tree in self._ensemble:
            original_ruleset = self.get_base_ruleset(
                self.get_tree_dict(base_tree))
            rulesets.append(original_ruleset)
            global_condition_map.update(original_ruleset.condition_map)
        return rulesets, global_condition_map

    def create_new_rule(self, node_index, tree_dict, condition_set=None,
                        logit_score=None, weights=None,
                        tree_index=None, class_index=None):
        """ Creates a new rule with all the information in the parameters

        :param node_index: the index of the leaf node

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        :param condition_set: set of :class:`rulecosi.rule.Condition` objects
        of the new rule

        :param logit_score: logit_score of the rule (only applies for
        Gradient Boosting Trees)

        :param weights: weight of the new rule

        :param class_index: index of the class that this rule predicts

        :param tree_index: index of the tree inside the ensemble

        :return: a :class:`rulecosi.rules.Rule` object
        """
        if condition_set is None:
            condition_set = {}
        value = tree_dict['value']
        n_samples = tree_dict['n_samples']

        if weights is not None:
            weight = weights[tree_index]
        else:
            weight = None
        class_dist = (value[node_index] / value[node_index].sum()).reshape(
            (len(self.classes_),))
        y_class_index = np.argmax(class_dist)
        y = np.array([self.classes_[y_class_index]])

        return Rule(frozenset(condition_set), class_dist=class_dist,
                    ens_class_dist=class_dist,
                    local_class_dist=class_dist,
                    logit_score=logit_score, y=y,
                    y_class_index=y_class_index,
                    n_samples=n_samples[node_index], classes=self.classes_,
                    weight=weight)


class GBMClassifierRuleExtractor(BaseRuleExtractor):
    """ Rule extraction for a Gradient Boosting Tree ensemble classifier.
    This class accept just sklearn GBM implementation.

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:
        - :class:`sklearn.ensemble.GradientBoostingClassifier`


    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def get_tree_dict(self, base_tree, n_nodes=0):
        """ Tree arrays plus, for multiclass, the leaf reached by every
        training record (used to compute the ensemble's mean predicted
        distribution over each leaf's records)."""
        d = super().get_tree_dict(base_tree, n_nodes)
        if len(self.classes_) > 2 and hasattr(base_tree, 'apply'):
            d['leaf_ids'] = base_tree.apply(np.asarray(self.X, dtype=np.float32))
        return d

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """
        rulesets = []
        global_condition_map = dict()
        if len(self.classes_) > 2:
            self._ens_proba_train = np.asarray(
                self._ensemble.predict_proba(self.X), dtype=float)
        for tree_index, base_trees in enumerate(self._ensemble):
            original_ruleset = None
            for class_index, base_tree in enumerate(base_trees):
                if len(self.classes_) > 2:
                    if class_index == 0:
                        original_ruleset = self.get_base_ruleset(
                            self.get_tree_dict(base_tree),
                            class_index=class_index, tree_index=tree_index)
                        global_condition_map.update(
                            original_ruleset.condition_map)
                    else:
                        class_ruleset = self.get_base_ruleset(
                            self.get_tree_dict(base_tree),
                            class_index=class_index, tree_index=tree_index)
                        global_condition_map.update(
                            original_ruleset.condition_map)
                        original_ruleset.rules += class_ruleset.rules
                        original_ruleset.condition_map.update(
                            class_ruleset.condition_map)
                else:
                    original_ruleset = self.get_base_ruleset(
                        self.get_tree_dict(base_tree),
                        class_index=None, tree_index=tree_index)
            rulesets.append(original_ruleset)
            global_condition_map.update(original_ruleset.condition_map)
        return rulesets, global_condition_map

    def create_new_rule(self, node_index, tree_dict, condition_set=None,
                        logit_score=None, weights=None,
                        tree_index=None, class_index=None):
        """ Creates a new rule with all the information in the parameters

        :param node_index: the index of the leaf node

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        :param condition_set: set of :class:`rulecosi.rule.Condition` objects
        of the new rule

        :param logit_score: logit_score of the rule (only applies for
        Gradient Boosting Trees)

        :param weights: weight of the new rule

        :param tree_index: index of the tree inside the ensemble

        :param class_index: index of the class that this rule predicts

        :return: a :class:`rulecosi.rules.Rule` object
        """
        if condition_set is None:
            condition_set = {}
        value = tree_dict['value']
        n_samples = tree_dict['n_samples']

        if tree_index == 0:
            init = self._get_gbm_init()
        else:
            init = np.zeros(value[node_index].shape)

        logit_score = init + value[node_index]

        if len(self.classes_) == 2:
            raw_to_proba = expit(logit_score)
            class_dist = get_class_dist(raw_to_proba)
        else:
            # A class-k tree only changes the score of class k, so the
            # rule's vector is the ensemble's mean prediction over the
            # training records in the leaf.
            in_leaf = self._records_in_leaf(tree_dict, node_index,
                                            condition_set)
            if in_leaf.any():
                class_dist = self._ensemble_proba_train()[in_leaf].mean(axis=0)
            else:
                z = np.asarray(init, dtype=float).ravel().copy()
                if z.size != len(self.classes_):
                    z = np.zeros(len(self.classes_), dtype=float)
                z[class_index] += float(np.ravel(value[node_index])[0])
                class_dist = softmax(z)

        y_class_index = np.argmax(class_dist)
        y = np.array([self.classes_[y_class_index]])
        return Rule(frozenset(condition_set), class_dist=class_dist,
                    ens_class_dist=class_dist,
                    local_class_dist=class_dist,
                    logit_score=logit_score, y=y,
                    y_class_index=y_class_index,
                    n_samples=n_samples[node_index], classes=self.classes_,
                    weight=weights)

    def _get_gbm_init(self):
        """get the initial estimate of a GBM ensemble

        :return: a double value of the initial estimate of the GBM ensemble
        """
        return self._ensemble._raw_predict_init(self.X[0].reshape(1, -1))

    def _ensemble_proba_train(self):
        """ Class probabilities predicted by the ensemble for the training
        records (multiclass only), computed once.

        :return: array of shape (n_samples, n_classes)
        """
        if getattr(self, '_ens_proba_train', None) is None:
            self._ens_proba_train = np.asarray(
                self._ensemble.predict_proba(self.X), dtype=float)
        return self._ens_proba_train

    def _records_in_leaf(self, tree_dict, node_index, condition_set):
        """ Training records that reach a leaf (multiclass only).

        scikit-learn trees give the leaf of every record directly
        ('leaf_ids'). For the other implementations, the records are the
        ones that satisfy all the conditions of the rule of the leaf.

        :return: array of booleans of shape (n_samples,)
        """
        leaf_ids = tree_dict.get('leaf_ids') \
            if isinstance(tree_dict, dict) else None
        if leaf_ids is not None:
            return leaf_ids == node_index
        if getattr(self, '_X_train_float', None) is None:
            self._X_train_float = np.asarray(self.X, dtype=float)
        in_leaf = np.ones(self._X_train_float.shape[0], dtype=bool)
        for _, condition in condition_set:
            in_leaf &= np.asarray(
                condition.satisfies_array(self._X_train_float), dtype=bool)
        return in_leaf


class XGBClassifierExtractor(GBMClassifierRuleExtractor):
    """ Rule extraction for a Gradient Boosting Tree ensemble classifier.
    This class accept only XGB implementation

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:
            - :class:`xgboost.XGBClassifier`

    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """
        rulesets = []
        global_condition_map = dict()
        booster = self._ensemble.get_booster()
        # names given to the booster so that each split of the dump names
        # its column; works for a pandas Index, a list, an array or None
        if self._column_names is None:
            self._dump_feature_names = [f'f{i}' for i in
                                        range(np.shape(self.X)[1])]
        else:
            self._dump_feature_names = [str(c) for c in self._column_names]
        booster.feature_names = self._dump_feature_names
        xgb_tree_dicts = booster.get_dump(dump_format='json')
        n_nodes = booster.trees_to_dataframe()[['Tree', 'Node']].groupby(
            'Tree').count().to_numpy()
        if len(self.classes_) > 2:
            t_idx = 0
            for tid in range(self._ensemble.n_estimators):
                current_tree_rules = []
                current_tree_condition_map = dict()
                for cid, _ in enumerate(self.classes_):
                    original_ruleset = self.get_base_ruleset(
                        self.get_tree_dict(xgb_tree_dicts[t_idx],
                                           n_nodes[t_idx]),
                        class_index=cid, tree_index=tid)
                    current_tree_rules.extend(original_ruleset.rules)
                    current_tree_condition_map.update(
                        original_ruleset.condition_map)
                    t_idx += 1
                current_tree_ruleset = RuleSet(current_tree_rules,
                                               current_tree_condition_map,
                                               classes=self.classes_, inference_mode=self.inference_mode)
                global_condition_map.update(current_tree_ruleset.condition_map)
                rulesets.append(current_tree_ruleset)
            return rulesets, global_condition_map

        else:  # binary classification

            for t_idx, xgb_t_dict in enumerate(xgb_tree_dicts):
                original_ruleset = self.get_base_ruleset(
                    self.get_tree_dict(xgb_t_dict, n_nodes[t_idx]),
                    class_index=0, tree_index=t_idx)
                rulesets.append(original_ruleset)
                global_condition_map.update(original_ruleset.condition_map)
            return rulesets, global_condition_map


    def get_tree_dict(self, base_tree, n_nodes=0):
        """ Create a dictionary with the information inside the base_tree

        :param base_tree: :class: `sklearn.tree.Tree` object wich is an array
        representation of a tree

        :param n_nodes: number of nodes in the tree

        :return: a dictionary conatining the information of the base_tree
        """
        tree_dict = {'children_left': np.full(n_nodes, fill_value=-1),
                     'children_right': np.full(n_nodes, fill_value=-1),
                     'feature': np.full(n_nodes, fill_value=0),
                     'threshold': np.full(n_nodes, fill_value=0.0),
                     'value': np.full(n_nodes, fill_value=0.0),
                     'n_samples': np.full(n_nodes, fill_value=-1),
                     'n_nodes': n_nodes}

        tree = json.loads(base_tree)
        self._populate_tree_dict(tree, tree_dict)
        return tree_dict

    def _populate_tree_dict(self, tree, tree_dict):
        """ Populate the tree dictionary specifically for this type of GBM
        implementation. This is needed because each GBM implementation output
        the trees in different formats

        :param tree: the current tree to be used as a source

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        """
        node_id = tree['nodeid']
        if 'leaf' in tree:
            tree_dict['value'][node_id] = tree['leaf']
            return
        if 'children' in tree:
            tree_dict['children_left'][node_id] = tree['children'][0]['nodeid']
            tree_dict['children_right'][node_id] = tree['children'][1]['nodeid']
            # feature names are set before dumping, so the split names the
            # column
            tree_dict['feature'][node_id] = \
                self._dump_feature_names.index(tree['split'])
            # XGBoost compares values and thresholds in single precision.
            # The threshold of the rule is the middle point between the
            # threshold of the tree and the single-precision number before
            # it, so the rule sends every record to the same side as the tree.
            thr = np.float32(tree['split_condition'])
            prev = np.nextafter(thr, np.float32(-np.inf))
            tree_dict['threshold'][node_id] = (float(prev) + float(thr)) / 2
            self._populate_tree_dict(tree['children'][0], tree_dict)
            self._populate_tree_dict(tree['children'][1], tree_dict)

    def get_split_operators(self):
        """ Return the operator applied for the left and right branches of
        the tree. This function is needed because different implementations
        of trees use different operators for the children nodes.

        :return: a tuple containing the left and right operator used for
        creating conditions
        """
        op_left = operator.lt
        op_right = operator.ge
        return op_left, op_right

    def _get_gbm_init(self):
        """Initial raw score of the ensemble, in the leaf values' own space.

         :return: a double value of the initial estimate of the GBM ensemble
        """

        _, counts = np.unique(self.y, return_counts=True)
        p = counts / counts.sum()
        if len(counts) == 2:
            p1 = float(np.clip(p[1], self.eps, 1 - self.eps))
            return float(np.log(p1 / (1 - p1)))      # log-odds, positive class
        return np.log(np.clip(p, self.eps, None))    # per-class log priors



class LGBMClassifierExtractor(GBMClassifierRuleExtractor):
    """ Rule extraction for a Gradient Boosting Tree ensemble classifier.
    This class accept only Light GBM implementation

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:
            - :class:`lightgbm.LGBMClassifier`


    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """
        rulesets = []
        global_condition_map = dict()
        booster = self._ensemble.booster_
        lgbm_tree_dicts = booster.dump_model()['tree_info']

        if len(self.classes_) > 2:
            t_idx = 0
            for tid in range(self._ensemble.n_estimators):
                current_tree_rules = []
                current_tree_condition_map = dict()
                for cid, _ in enumerate(self.classes_):
                    n_nodes = count_keys(lgbm_tree_dicts[t_idx],
                                         'split_index') + \
                              count_keys(lgbm_tree_dicts[t_idx], 'leaf_index')
                    original_ruleset = self.get_base_ruleset(
                        self.get_tree_dict(lgbm_tree_dicts[t_idx],
                                           n_nodes),
                        class_index=cid, tree_index=tid)
                    current_tree_rules.extend(original_ruleset.rules)
                    current_tree_condition_map.update(
                        original_ruleset.condition_map)
                    t_idx += 1
                current_tree_ruleset = RuleSet(current_tree_rules,
                                               current_tree_condition_map,
                                               classes=self.classes_, inference_mode=self.inference_mode)
                global_condition_map.update(current_tree_ruleset.condition_map)
                rulesets.append(current_tree_ruleset)
            return rulesets, global_condition_map

        else:  # binary classification
            for tree_index, lgbm_tree_dict in enumerate(lgbm_tree_dicts):
                n_nodes = count_keys(lgbm_tree_dict, 'split_index') + \
                          count_keys(lgbm_tree_dict, 'leaf_index')

                original_ruleset = self.get_base_ruleset(
                    self.get_tree_dict(lgbm_tree_dict, n_nodes),
                    class_index=0, tree_index=tree_index)
                rulesets.append(original_ruleset)
                global_condition_map.update(original_ruleset.condition_map)
            return rulesets, global_condition_map


    def get_tree_dict(self, base_tree, n_nodes=0):
        """ Create a dictionary with the information inside the base_tree

        :param base_tree: :class: `sklearn.tree.Tree` object wich is an array
        representation of a tree

        :param n_nodes: number of nodes in the tree

        :return: a dictionary conatining the information of the base_tree
        """
        tree_dict = {'children_left': np.full(n_nodes, fill_value=-1),
                     'children_right': np.full(n_nodes, fill_value=-1),
                     'feature': np.full(n_nodes, fill_value=0),
                     'threshold': np.full(n_nodes, fill_value=0.0),
                     'value': np.full(n_nodes, fill_value=0.0),
                     'n_samples': np.full(n_nodes, fill_value=-1),
                     'n_nodes': n_nodes}

        self._populate_tree_dict(base_tree['tree_structure'], 0, 0, tree_dict)
        return tree_dict

    def _populate_tree_dict(self, tree, node_id, node_count, tree_dict):
        """ Populate the tree dictionary specifically for this type of GBM
        implementation. This is needed because each GBM implementation output
        the trees in different formats

        :param tree: the current tree to be used as a source

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        """
        if 'leaf_value' in tree:
            tree_dict['value'][node_id] = tree['leaf_value']
            return node_count
        if 'left_child' in tree:
            tree_dict['feature'][node_id] = tree['split_feature']
            tree_dict['threshold'][node_id] = tree['threshold']

            node_count = node_count + 1
            l_id = node_count
            tree_dict['children_left'][node_id] = l_id
            node_count = self._populate_tree_dict(tree['left_child'], l_id,
                                                  node_count, tree_dict)

            node_count = node_count + 1
            r_id = node_count
            tree_dict['children_right'][node_id] = r_id
            node_count = self._populate_tree_dict(tree['right_child'], r_id,
                                                  node_count, tree_dict)
            return node_count

    def _get_gbm_init(self):
        """Initial raw score of the ensemble, in the leaf values' own space.

         :return: a double value of the initial estimate of the GBM ensemble
        """

        _, counts = np.unique(self.y, return_counts=True)
        p = counts / counts.sum()
        if len(counts) == 2:
            p1 = float(np.clip(p[1], self.eps, 1 - self.eps))
            return float(np.log(p1 / (1 - p1)))  # log-odds, positive class
        return np.log(np.clip(p, self.eps, None))  # per-class log priors


class CatBoostClassifierExtractor(GBMClassifierRuleExtractor):
    """ Rule extraction for a Gradient Boosting Tree ensemble classifier.
    This class accept only CatBoost implementation

    Parameters
    ----------
    base_ensemble: BaseEnsemble object, default = None
        A BaseEnsemble estimator object. The supported types are:
            - :class:`catboost.CatBoostClassifier`


    column_names: array of string, default=None Array of strings with the
    name of the columns in the data. This is useful for displaying the name
    of the features in the generated rules.

    classes: ndarray, shape (n_classes,)
        The classes seen when fitting the ensemble.

    X: array-like, shape (n_samples, n_features)
        The training input samples.

    """

    def __init__(self, _ensemble, _column_names, classes_, X, y,
                 eps, inference_mode="decision_list"):
        super().__init__(_ensemble, _column_names, classes_, X, y,
                         eps, inference_mode=inference_mode)
        self._splits = None
        self._leaf_nodes = None

    def extract_rules(self):
        """ Main method for extracting the rules of tree ensembles

        :return: an array of :class:`rulecosi.rules.RuleSet'
        """
        rulesets = []
        global_condition_map = dict()
        with TemporaryDirectory() as tmp_dir_name:
            self._ensemble.save_model(path.join(tmp_dir_name, 'cat_tree.json'),
                                      format='json')
            cat_model = json.load(
                open(path.join(tmp_dir_name, 'cat_tree.json'), encoding='utf8'))
        cat_tree_dicts = cat_model['oblivious_trees']

        if len(self.classes_) > 2:
            for tid, cat_tree_dict in enumerate(cat_tree_dicts):
                current_tree_rules = []
                current_tree_condition_map = dict()
                tree_depth = len(cat_tree_dict['splits'])
                n_nodes = 2 ** (tree_depth + 1) - 1
                for cid, _ in enumerate(self.classes_):
                    original_ruleset = self.get_base_ruleset(
                        self.get_tree_dict(cat_tree_dict, n_nodes,
                                           class_index=cid),
                        class_index=cid, tree_index=tid)
                    # remove rules with logit_score = 0
                    original_ruleset.rules[:] = [rule for rule in
                                                 original_ruleset.rules
                                                 if np.any(rule.logit_score
                                                           != 0)]
                    current_tree_rules.extend(original_ruleset.rules)
                    current_tree_condition_map.update(
                        original_ruleset.condition_map)
                current_tree_ruleset = RuleSet(current_tree_rules,
                                               current_tree_condition_map,
                                               classes=self.classes_, inference_mode=self.inference_mode)
                global_condition_map.update(current_tree_ruleset.condition_map)
                rulesets.append(current_tree_ruleset)
            return rulesets, global_condition_map
        else:
            for tree_index, cat_tree_dict in enumerate(cat_tree_dicts):
                tree_depth = len(cat_tree_dict['splits'])
                n_nodes = 2 ** (tree_depth + 1) - 1

                original_ruleset = self.get_base_ruleset(
                    self.get_tree_dict(cat_tree_dict, n_nodes),
                    tree_index=tree_index)
                # remove rules with logit_score = 0
                original_ruleset.rules[:] = [rule for rule in
                                             original_ruleset.rules
                                             if rule.logit_score != 0]
                rulesets.append(original_ruleset)
                global_condition_map.update(original_ruleset.condition_map)
            return rulesets, global_condition_map


    def get_tree_dict(self, base_tree, n_nodes=0, class_index=None):
        """ Create a dictionary with the information inside the base_tree

        :param base_tree: :class: `sklearn.tree.Tree` object wich is an array
        representation of a tree

        :param n_nodes: number of nodes in the tree

        :param class_index: for multiclass models, the class whose leaf
        values are read. CatBoost stores the values of a tree as
        leaf_values[leaf * n_classes + class].


        :return: a dictionary conatining the information of the base_tree
        """
        tree_dict = {'children_left': np.full(n_nodes, fill_value=-1),
                     'children_right': np.full(n_nodes, fill_value=-1),
                     'feature': np.full(n_nodes, fill_value=0),
                     'threshold': np.full(n_nodes, fill_value=0.0),
                     'value': np.full(n_nodes, fill_value=0.0),
                     'n_samples': np.full(n_nodes, fill_value=-1),
                     'n_nodes': n_nodes}

        # copies, so that the dictionary of the model is not modified and a
        # tree can be read once per class
        self._splits = list(reversed(base_tree['splits']))
        leaf_values = list(base_tree['leaf_values'])
        if class_index is not None and len(self.classes_) > 2:
            leaf_values = leaf_values[class_index::len(self.classes_)]
        self._leaf_nodes = leaf_values
        self._populate_tree_dict(base_tree, 0, 0, 0, tree_dict)
        return tree_dict

    def _populate_tree_dict(self, tree, node_id, node_count, tree_level,
                            tree_dict):
        """ Populate the tree dictionary specifically for this type of GBM
        implementation. This is needed because each GBM implementation output
        the trees in different formats

        :param tree: the current tree to be used as a source

        :param tree_dict: a dictionary containing  the information of the
        base_tree (arrays on :class: `sklearn.tree.Tree` class

        """
        if tree_level == len(self._splits):
            tree_dict['value'][node_id] = self._leaf_nodes.pop(0)
            return node_count
        else:
            tree_dict['feature'][node_id] = self._splits[tree_level][
                'float_feature_index']
            tree_dict['threshold'][node_id] = self._splits[tree_level]['border']

            tree_level = tree_level + 1

            node_count = node_count + 1
            l_id = node_count

            node_count = node_count + 1
            r_id = node_count

            tree_dict['children_left'][node_id] = l_id
            node_count = self._populate_tree_dict(tree, l_id, node_count,
                                                  tree_level, tree_dict)

            tree_dict['children_right'][node_id] = r_id
            node_count = self._populate_tree_dict(tree, r_id, node_count,
                                                  tree_level, tree_dict)
            return node_count
    def _get_gbm_init(self):
        """Initial raw score of the ensemble, in the leaf values' own space.

         :return: a double value of the initial estimate of the GBM ensemble
        """

        _, counts = np.unique(self.y, return_counts=True)
        p = counts / counts.sum()
        if len(counts) == 2:
            p1 = float(np.clip(p[1], self.eps, 1 - self.eps))
            return float(np.log(p1 / (1 - p1)))  # log-odds, positive class
        return np.log(np.clip(p, self.eps, None))  # per-class log priors


class RuleExtractorFactory:
    """ Factory class for getting an implementation of a BaseRuleExtractor

    """

    def get_rule_extractor(base_ensemble, column_names, classes, X, y,
                           eps=1e-6, inference_mode = "decision_list"):
        """

        :param base_ensemble: BaseEnsemble object, default = None
            A BaseEnsemble estimator object. The supported types are:
           - :class:`sklearn.ensemble.RandomForestClassifier`
           - :class:`sklearn.ensemble.BaggingClassifier`
           - :class:`sklearn.ensemble.GradientBoostingClassifier`
           - :class:`xgboost.XGBClassifier`
           - :class:`catboost.CatBoostClassifier`
           - :class:`lightgbm.LGBMClassifier`

        :param column_names: array of string, default=None Array of strings
        with the name of the columns in the data. This is useful for
        displaying the name of the features in the generated rules.

        :param classes: ndarray, shape (n_classes,)
            The classes seen when fitting the ensemble.

        :param X: array-like, shape (n_samples, n_features)
         The training input samples.

        :return: A BaseRuleExtractor class implementation instantiated object
        to be used for extracting rules from trees
        """
        if isinstance(base_ensemble, (
                AdaBoostClassifier, BaggingClassifier, RandomForestClassifier)):
            return ClassifierRuleExtractor(base_ensemble, column_names, classes,
                                           X, y, eps, inference_mode=inference_mode)
        elif isinstance(base_ensemble, GradientBoostingClassifier):
            return GBMClassifierRuleExtractor(base_ensemble, column_names,
                                              classes, X, y, eps, inference_mode=inference_mode)
        elif str(
                base_ensemble.__class__) == "<class 'xgboost.sklearn.XGBClassifier'>":
            return XGBClassifierExtractor(base_ensemble, column_names, classes,
                                          X, y, eps, inference_mode=inference_mode)
        elif str(
                base_ensemble.__class__) == "<class 'lightgbm.sklearn.LGBMClassifier'>":
            return LGBMClassifierExtractor(base_ensemble, column_names, classes,
                                           X, y, eps, inference_mode=inference_mode)
        elif str(
                base_ensemble.__class__) == "<class 'catboost.core.CatBoostClassifier'>":
            return CatBoostClassifierExtractor(base_ensemble, column_names,
                                               classes, X, y, eps, inference_mode=inference_mode)
        elif isinstance(base_ensemble, DecisionTreeClassifier):
            return DecisionTreeRuleExtractor(base_ensemble, column_names,
                                             classes, X, y, eps, inference_mode=inference_mode)
