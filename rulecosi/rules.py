""" Supporting classes for handling rulesets, rules and conditions for RuleCOSI

"""

import json
import operator
from functools import reduce

import numpy as np
import pandas as pd


from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.utils import check_array

op_dict = {'eq': '=',
           'gt': '>',
           'lt': '<',
           'ge': '≥',
           'le': '≤',
           'ne': '!='}


class RuleSet:
    """ A set of ordered rules that can be used to make predictions.

    Parameters
    ----------
    rules : array of Rules, default=None
        Rules belonging to the ruleset

    condition_map: dictionary of <condition_id, Condition>, default=None
    Dictionary of Conditions used in the ruleset. condition_id is an integer
    uniquely identifying the Condition.

    ruleset: Ruleset
        If different than None, copy that ruleset properties into this object


    """

    def __init__(self, rules=None, condition_map=None, ruleset=None,
                 classes=None, inference_mode = "decision_list"):
        if condition_map is None:
            condition_map = {}
        if rules is None:
            rules = []
        if classes is None:
            classes = np.array([0, 1])
        if isinstance(classes[0], (list, tuple, np.ndarray)):
            self.y_shape = len(classes[0])
        else:
            self.y_shape = 1
        if ruleset is None:
            self.rules = rules
            self.condition_map = condition_map
            self.n_total_ant = 0
            self.n_uniq_ant = 0
            self.classes = classes
        else:
            self.rules = ruleset.rules
            self.condition_map = ruleset.condition_map
            self.n_total_ant = ruleset.n_total_ant
            self.n_uniq_ant = ruleset.n_uniq_ant
            self.classes = ruleset.classes
        self.f1_score = 0
        self.accuracy_score = 0
        self.roc_auc = 0
        self.class_type = None
        self.inference_mode = inference_mode

        if isinstance(self.classes[0], str):
            long_idx = max(enumerate(self.classes), key=lambda x: len(x[1]))[0]
            self.class_type = self.classes[long_idx].dtype
        else:
            self.class_type = self.classes[0].dtype


    def prune_condition_map(self):
        """Prune the condition map in this ruleset to contain only the
        conditions present in the rules

        """
        condition_set = {cond[0]
                         for rule in self.rules
                         for cond in rule.A}
        self.condition_map = {key: self.condition_map[key] for key in
                              condition_set}

    def ordered_condition_map(self):
        if self.condition_map is not None:
            return {k: v for k, v
                    in sorted(self.condition_map.items(),
                              key=lambda item: str(item[1]))}

    def ordered_by_rule_condition_map(self):
        ordered_cond_map = dict()
        if self.condition_map is not None:
            for rule in self.rules:
                ordered_cond_map.update({k: v for k, v
                                         in sorted(rule.A,
                                                   key=lambda item: str(
                                                       item[1]))})
        return ordered_cond_map

    def __str__(self):
        return_str = ''
        i = 1
        for rule in self.rules:
            rule_string = 'r_{}: '.format(i)
            rule_string = rule_string + ' ˄ '.join(
                map(lambda cond: str(cond[1]), rule.A))
            rule_string += ' → ' + str(rule.y)
            rule_string += '\n'
            return_str += rule_string
            i += 1
        return return_str

    def __repr__(self):
        return str(self)

    def __iter__(self):
        return iter(self.rules)

    def to_dict(self):
        """ Return the ruleset as a dictionary of JSON-serializable values.

        Rules keep their order, conditions their exact thresholds, and every
        stored probability vector is included, so :meth:`from_dict` rebuilds a
        ruleset with the same predictions and probabilities.
        """
        from ._version import __version__
        classes = np.asarray(self.classes)
        return {
            'format': 'rulecosi.RuleSet',
            'rulecosi_version': __version__,
            'classes': classes.tolist(),
            'inference_mode': self.inference_mode,
            'f1_score': _to_builtin(self.f1_score),
            'accuracy_score': _to_builtin(self.accuracy_score),
            'roc_auc': _to_builtin(self.roc_auc),
            'rules': [rule.to_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, d):
        """ Build a ruleset from the output of :meth:`to_dict`."""
        if d.get('format') != 'rulecosi.RuleSet':
            raise ValueError("Not a serialized rulecosi RuleSet.")
        classes = np.array(d['classes'])
        rules = [Rule.from_dict(rd, classes) for rd in d['rules']]
        condition_map = {cond_id: cond
                         for rule in rules for cond_id, cond in rule.A}
        ruleset = cls(rules, condition_map, classes=classes,
                      inference_mode=d['inference_mode'])
        ruleset.f1_score = d.get('f1_score', 0)
        ruleset.accuracy_score = d.get('accuracy_score', 0)
        ruleset.roc_auc = d.get('roc_auc', 0)
        return ruleset

    def to_json(self, path=None, indent=None):
        """ Serialize the ruleset to JSON (see :meth:`to_dict`).

        :param path: if given, the JSON is also written to this file.
        :param indent: indentation passed to :func:`json.dumps`.
        :return: the JSON string.
        """
        text = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    @classmethod
    def from_json(cls, source):
        """ Load a ruleset written by :meth:`to_json`.

        :param source: a JSON string or the path of a JSON file.
        """
        text = source.strip()
        if not text.startswith('{'):
            with open(source, encoding='utf-8') as f:
                text = f.read()
        return cls.from_dict(json.loads(text))

    def compute_interpretability_measures(self):
        """Compute the following interpretability measures:

        - n_rules: number of rules
        - n_uniq_ant: number of unique antecedents or conditions
        - n_total_ant: total number of antecedents or conditions

        """
        self.prune_condition_map()
        n_uniq_ant = len(self.condition_map)
        n_total_ant = 0
        for rule in self.rules:
            n_total_ant += len(rule.A)
        return len(self.rules), n_uniq_ant, n_total_ant

    def compute_class_perf(self, X, y_true, metric='f1'):
        """ Compute the classification performance measures of this RuleSet

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input samples.

        y_true : array-like, shape (n_samples,)
            The real target value

        metric : string or func, default='f1'
            Metric that is computed for this RuleSet. The accepted measures
            are:

            - 'f1' for F-measure
            - 'roc_auc' for AUC under the ROC curve
            - 'accuracy' for Accuracy
            - if func you can use a function returned from create_metric
              from sklearn
        """
        if metric == 'roc_auc':
            y_score = self.predict_proba(X)
            self.roc_auc = roc_auc_score(y_true, y_score[:, 1])
        else:
            y_pred = self.predict(X)

            if metric == 'f1':
                self.f1_score = f1_score(y_true, y_pred, average='macro')
            elif metric == 'accuracy':
                self.accuracy_score = accuracy_score(y_true, y_pred)
            else:
                self.f1_score = f1_score(y_true, y_pred, average='macro')

    def compute_class_perf_fast(self, y_pred, y_true,
                                metric='f1'):
        """ Compute the classification performance measures of this RuleSet
        faster, by having the predictions already computed

        Parameters
        ----------
        y_pred : array-like, shape (n_samples,)
            Predictions of the ruleset

        X : array-like, shape (n_samples, n_features)
            The input samples.

        y_true : array-like, shape (n_samples,)
            The real target value

        metric : string, default='f1'
            Metric that is computed for this RuleSet. The accepted measures
            are:

            - 'f1' for F-measure
            - 'roc_auc' for AUC under the ROC curve
            - 'accuracy' for Accuracy
        """

        if metric == 'f1':
            self.f1_score = f1_score(y_true, y_pred, average='macro')
        elif metric == 'accuracy':
            self.accuracy_score = accuracy_score(y_true, y_pred)
        else:
            self.f1_score = f1_score(y_true, y_pred, average='macro')

    def metric(self, metric='f1'):
        """ Return the metric value of this RuleSet

        Parameters
        ----------
        metric : string, default='f1'
            The accepted measures are:

            - 'f1' for F-measure
            - 'roc_auc' for AUC under the ROC curve
            - 'accuracy' for Accuracy
        """
        if metric == 'f1':
            return self.f1_score
        elif metric == 'roc_auc':
            return self.roc_auc
        elif metric == 'accuracy':
            return self.accuracy_score
        else:
            return self.f1_score

    def compute_all_classification_performance(self, X, y_true):
        """ Compute all the classification performance measures of this RuleSet

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input samples.

        y_true : array-like, shape (n_samples,)
            The real target value
        """
        X = check_array(X)
        y_pred = self.predict(X)
        y_score = self.predict_proba(X)
        self.f1_score = f1_score(y_true, y_pred, average='macro')
        self.accuracy_score = accuracy_score(y_true, y_pred)
        self.roc_auc = roc_auc_score(y_true, y_score[:, 1])

    def predict(self, X):
        """ Make predictions for the input values in X.

        :param X: X : array-like, shape (n_samples, n_features)
            The input samples.
        :return: y_pred: array-like, shape (n_samples,)
            The predicted target values
        """
        return np.ravel(self._predict(X, proba=False, inference_mode=self.inference_mode)[0])

    def predict_proba(self, X, proba_kind=None):
        """ Make probability predictions for the input values in X.

         :param X: X : array-like, shape (n_samples, n_features)
             The input samples.

         :param proba_kind: None, 'ensemble', 'empirical' or 'mixture'.
             Which stored rule probability vector to return (see
             :meth:`Rule.get_proba`). None uses each rule's active
             ``class_dist``.

         :return:  ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples.

         """
        return self._predict(X, proba=True, inference_mode=self.inference_mode,
                             proba_kind=proba_kind)[0]

    def _predict(self, X, proba=False, inference_mode="decision_list",
                 proba_kind=None):

        """ Make predictions for the input values in X.

        :param X: X : array-like, shape (n_samples, n_features)
            The input samples.

        :param proba: boolean, default=False Determines if the predictions
        are the target values or target probability values.

        :return: (y_pred, covered_mask): tuple containing:
                 0 - array-like, shape (n_samples,) or  ndarray of shape
                 (n_samples, n_classes)

                 1 - array of booleans containing the mask of covered masks by
                 this RuleSet

            The predicted target values or target probabilities

        """
        if inference_mode == "decision_list":
            if proba:
                prediction = np.zeros(
                    (X.shape[0], self.classes.shape[0]))
            else:
                prediction = np.zeros((X.shape[0], self.y_shape),
                                      dtype=self.class_type)

            # records already covered by an earlier rule
            covered_mask = np.zeros((X.shape[0],), dtype=bool)
            for i, rule in enumerate(self.rules):
                r_pred, r_mask = rule.predict(X, proba=proba, proba_kind=proba_kind)
                remaining_covered_mask = ~covered_mask & r_mask
                prediction[remaining_covered_mask] = r_pred[remaining_covered_mask]
                covered_mask = covered_mask | r_mask
                if covered_mask.sum() == X.shape[0]:
                    break

            return prediction, covered_mask
        if inference_mode != "aggregate":
            raise ValueError(f"Unknown inference_mode: {inference_mode}")

            # aggregate mode
        n = X.shape[0]
        K = self.classes.shape[0]

        # identify default rule (empty antecedent) if exists
        default_rule = None
        non_default_rules = []
        for r in self.rules:
            if len(r.A) == 0:
                default_rule = r
            else:
                non_default_rules.append(r)

        fired_any = np.zeros((n,), dtype=bool)

        if proba:
            proba_sum = np.zeros((n, K), dtype=float)
            for r in non_default_rules:
                r_pred, r_mask = r.predict(X, proba=True, proba_kind=proba_kind)
                if r_mask.any():
                    proba_sum[r_mask] += r_pred[r_mask]
                    fired_any[r_mask] = True

            # if no rules fired: fall back to default if present else uniform
            if default_rule is not None:
                d_pred, _ = default_rule.predict(X, proba=True, proba_kind=proba_kind)
                proba_sum[~fired_any] = d_pred[~fired_any]
            else:
                proba_sum[~fired_any] = 1.0 / K

            # normalize rows
            row_sums = proba_sum.sum(axis=1, keepdims=True)
            row_sums[row_sums <= 0] = 1.0
            proba_sum = proba_sum / row_sums
            return proba_sum, (fired_any if default_rule is None else np.ones_like(fired_any, dtype=bool))

        # class prediction from aggregate proba
        proba_pred, covered = self._predict(X, proba=True, inference_mode="aggregate",
                                             proba_kind=proba_kind)
        y_idx = np.argmax(proba_pred, axis=1)
        y_hat = self.classes[y_idx]
        if self.y_shape == 1:
            y_hat = y_hat.reshape((n, 1)).astype(self.class_type)
        return y_hat, covered


    def print_rules(self, return_object=None, heuristics_digits=4,
                    condition_digits=3):
        """ Print the rules in a string format. It can also return an object
        containing the rules and its heuristics

        Parameters
        ----------
        return_object : string, default=None
            Indicates if the rules should be returned in an object. Possible
            values are:

            - 'string': it returns a string containing the rules in a readable
              format
            - 'dataframe': returns a :class:`pandas.DataFrame` object
              containing the rules
            - 'dict': returns a dictionary object containing the rules

        heuristics_digits : int, default=4
            Number of decimal digits to be displayed in the heuristics of the
            rules

        condition_digits : int, default=3
            Number of decimal digits to be displayed in the conditions of the
            rules

        Returns
        -------
        str, :class:`pandas.DataFrame` or dict
            The rules in the requested object, or None when ``return_object``
            is None and the rules are printed.
        """

        return_str = 'cov \tconf \tsupp \tsamples \t\trule\n'
        columns = ['cov', 'conf', 'supp', 'samples', '#', 'A', 'y']        
        rule_rows = []
        rules_dict = {
            'number of rules': len(self.rules),
            'accuracy': self.accuracy_score,
            'f-measure': self.f1_score,
            'rules': list() 
            }
        i = 1
        for rule in self:            
            samples = ','.join(rule.n_samples.astype(str))
            samples = f'[{samples}]'
            if len(samples) > 7:
                sample_tab = '\t'
            else:
                sample_tab = '\t\t'
            rule_string = f'{rule.cov:.{heuristics_digits}f}\t' \
                          f'{rule.conf:.{heuristics_digits}f}\t' \
                          f'{rule.supp:.{heuristics_digits}f}\t' \
                          f'{samples}{sample_tab}r_{i}: '
            rule_row = [f'{rule.cov:.{heuristics_digits}f}',
                        f'{rule.conf:.{heuristics_digits}f}',
                        f'{rule.supp:.{heuristics_digits}f}', samples, f'r_{i}']
            rule_d = {
                'rule_id' : i,
                'Coverage of the rule': f'{rule.cov:.{heuristics_digits}f}',
                'Confidence of the rule': f'{rule.conf:.{heuristics_digits}f}',
                'Support of the rule': f'{rule.supp:.{heuristics_digits}f}',
                'Sample distribution of the rule': samples,
            }
            if len(rule.A) == 0:
                rule_string = rule_string + '( )'
                rule_row.append('()')
                rule_d['Body of the rule'] = '()'
                rule_d['is default rule'] = True
            else:
                A_string = ' ˄ '.join(sorted([cond[1].__str__(
                    digits=condition_digits) for cond in rule.A]))
                rule_string = rule_string + A_string
                rule_row.append(A_string)
                rule_d['Body of the rule'] = A_string
                rule_d['is default rule'] = False
            rule_string += ' → ' + str(rule.y)
            rule_row.append(rule.y)
            rule_d['Head of the rule'] = rule.y.item()
            rule_string += '\n'
            return_str += rule_string
            i += 1
            rule_rows.append(rule_row)
            rules_dict['rules'].append(rule_d)
        if return_object is not None:
            if return_object == 'string':
                return return_str
            elif return_object == 'dataframe':
                return pd.DataFrame(data=rule_rows, columns=columns)
            elif return_object == 'dict':
                return rules_dict
            else:
                return return_str
        else:
            print(return_str)


_Y_STR = {}


def _y_str(y):
    """str(y), cached per dtype, shape and value (numpy's array printer is
    slow)."""
    if not isinstance(y, np.ndarray) or y.dtype.hasobject:
        return str(y)
    key = (y.dtype.str, y.shape, y.tobytes())
    text = _Y_STR.get(key)
    if text is None:
        text = _Y_STR[key] = str(y)
    return text


class Rule:
    """ Represents a single rule which has the form r: A -> y.

        A is a set of conditions also called body of the rule.
        y is the predicted class, also called head of the rule.
    """

    def __init__(self, conditions, class_dist=None, ens_class_dist=None,
                 local_class_dist=None, logit_score=None,
                 y=None, y_class_index=None, n_samples=None,
                 n_outputs=1, classes=None, weight=0):
        if classes is None:
            self.classes = [0, 1]
        else:
            self.classes = list(classes)
        self.n_classes = len(self.classes)
        if class_dist is None:
            class_dist = np.array(
                [1.0 / self.n_classes for _ in self.classes])
        if n_samples is None:
            self.n_samples = np.array([0 for _ in self.classes])
        else:
            self.n_samples = n_samples

        self.A = conditions
        self.class_dist = class_dist
        self.ens_class_dist = ens_class_dist
        self.local_class_dist = local_class_dist
        self.logit_score = logit_score
        self.y = y
        self.class_index = y_class_index
        self.n_outputs = n_outputs
        self.cov = 0
        self.supp = 0
        self.conf = 0
        self.conf_mean = 0
        self.weight = weight
        self.heuristics_dict = None
        # probability vectors by kind, set after fitting
        self.proba_ = {}

        if len(self.A) == 0:
            string_repr = '( )'
        else:
            string_repr = ' ˄ '.join(
                sorted([cond[1].str for cond in self.A]))
        string_repr += ' → ' + _y_str(self.y)
        self.str = string_repr

    def __str__(self):
        return self.str

    def update_string_representation(self):
        if len(self.A) == 0:
            string_repr = '( )'
        else:
            string_repr = ' ˄ '.join(
                sorted([cond[1].str for cond in self.A]))
        string_repr += ' → ' + _y_str(self.y)
        self.str = string_repr

    def __repr__(self):
        return str(self)

    def __eq__(self, other):
        """Overrides the default implementation"""
        if isinstance(other, Rule):
            if id(self) == id(other):
                return True
            if self.A != other.A:
                return False
            return self.y == other.y
        return False

    def __hash__(self):
        return hash((self.A, tuple(self.y)))

    PROBA_KINDS = ('ensemble', 'empirical', 'mixture')

    def get_proba(self, kind=None):
        """ Return the class probability vector of this rule.

        :param kind: None returns the active ``class_dist`` (the one chosen
            by ``rule_proba`` at fit time). 'ensemble' returns the
            ensemble-derived vector (source-leaf distribution, averaged when
            rules are merged, as in RuleCOSI+). 'empirical' returns the class
            frequencies of the training records covered by the antecedent.
            'mixture' returns the RCProb support-adaptive mixture.
            The default rule (empty antecedent) returns its class_dist for
            every kind.
        """
        if kind is None or len(self.A) == 0:
            return self.class_dist
        if kind not in self.PROBA_KINDS:
            raise ValueError(f"proba kind must be None or one of "
                             f"{self.PROBA_KINDS}, got {kind!r}.")
        if kind == 'ensemble':
            if 'ensemble' in self.proba_:
                return self.proba_['ensemble']
            if self.ens_class_dist is None:
                raise ValueError("This rule has no ensemble-derived vector.")
            return np.asarray(self.ens_class_dist, dtype=float).reshape(
                (self.n_classes,))
        if kind not in self.proba_:
            raise ValueError(f"Rule probability of kind {kind!r} was not "
                             f"computed for this rule.")
        return self.proba_[kind]

    def predict(self, X, proba=False, proba_kind=None):
        """ Make predictions for the input values in X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input samples.

        proba : boolean, default=False
            Determines if the predictions are the target values or target
            probability values.

        proba_kind : str, default=None
            See :meth:`get_proba`; only used when proba=True.

        Returns
        -------
        (y_pred, covered_mask) : tuple
            ``y_pred`` is an array of shape (n_samples,), or an ndarray of
            shape (n_samples, n_classes) when proba=True. ``covered_mask`` is
            an array of booleans with the mask of the records covered by this
            rule.
        """
        mask = np.ones((X.shape[0]), dtype=bool)

        if len(self.A) > 0:
            mask = reduce(operator.and_,
                          [cond[1].satisfies_array(X) for cond in
                           self.A])
        if proba:
            vec = self.get_proba(proba_kind)
            prediction = np.zeros((X.shape[0], vec.shape[0]))
            prediction[mask] = vec
        else:
            prediction = np.zeros((X.shape[0], self.y.shape[0]),
                                  dtype=self.y.dtype)
            prediction[mask] = self.y
        return prediction, mask

    def get_condition(self, att_index):
        """ Returns the condition belonging to the att_index

        Parameters
        ----------
        att_index : int
            The attribute index that wants to be retrieved.

        Returns
        -------
        Condition or None
            If the attribute exists, returns the attribute, otherwise
            returns None
        """
        for cond in self.A:
            if cond.get_attribute_index() == att_index:
                return cond
        return None

    def add_condition(self, condition):
        """ Add a condition to the rule

        :param condition: Condition to be added

        """
        if condition not in self.A:
            self.A.add(condition)

    def to_dict(self):
        """ Return the rule as a dictionary of JSON-serializable values."""
        conds = sorted((cond for _, cond in self.A),
                       key=lambda c: (c.att_index, c.op.__name__, c.value))
        return {
            'conditions': [{'att_index': c.att_index,
                            'att_name': str(c.att_name),
                            'op': c.op.__name__,
                            'value': float(c.value)} for c in conds],
            'y': _to_builtin(self.y),
            'class_index': _to_builtin(self.class_index),
            'class_dist': _to_builtin(self.class_dist),
            'ens_class_dist': _to_builtin(self.ens_class_dist),
            'local_class_dist': _to_builtin(self.local_class_dist),
            'proba': {k: _to_builtin(v) for k, v in self.proba_.items()},
            'n_samples': _to_builtin(self.n_samples),
            'cov': _to_builtin(self.cov),
            'conf': _to_builtin(self.conf),
            'conf_mean': _to_builtin(self.conf_mean),
            'supp': _to_builtin(self.supp),
            'weight': _to_builtin(self.weight),
            'logit_score': _to_builtin(self.logit_score),
        }

    @classmethod
    def from_dict(cls, d, classes):
        """ Build a rule from the output of :meth:`to_dict`."""
        classes = np.asarray(classes)

        def arr(v):
            return None if v is None else np.array(v, dtype=float)

        conds = []
        for c in d['conditions']:
            cond = Condition(c['att_index'], getattr(operator, c['op']),
                             c['value'], att_name=c['att_name'])
            conds.append((hash(cond), cond))
        rule = cls(frozenset(conds),
                   class_dist=arr(d['class_dist']),
                   ens_class_dist=arr(d['ens_class_dist']),
                   local_class_dist=arr(d['local_class_dist']),
                   logit_score=d['logit_score'],
                   y=np.array(d['y'], dtype=classes.dtype),
                   y_class_index=d['class_index'],
                   n_samples=np.array(d['n_samples']),
                   classes=classes, weight=d['weight'])
        rule.proba_ = {k: arr(v) for k, v in d['proba'].items()}
        rule.cov = d['cov']
        rule.conf = d['conf']
        rule.conf_mean = d['conf_mean']
        rule.supp = d['supp']
        return rule

    def set_heuristics(self, heuristics_dict, update_dict=True):
        if update_dict:
            self.heuristics_dict = heuristics_dict

        if 'class_dist' in heuristics_dict and heuristics_dict['class_dist'] is not None:
            self.class_dist = np.array(heuristics_dict['class_dist']).reshape((len(self.classes),))
        for kind in ('empirical', 'mixture'):
            v = heuristics_dict.get('proba_' + kind, None)
            if v is not None:
                self.proba_[kind] = np.array(v, dtype=float).reshape(
                    (len(self.classes),))

        self.supp = heuristics_dict['supp'][self.class_index]
        self.cov = heuristics_dict['cov']

        conf_mean = float(heuristics_dict['conf'][self.class_index])
        self.conf_mean = conf_mean
        if 'conf_lb' in heuristics_dict and heuristics_dict['conf_lb'] is not None:
            self.conf = float(heuristics_dict['conf_lb'][self.class_index])
        else:
            self.conf = conf_mean

        if self.cov > 0:
            self.n_samples = np.array(heuristics_dict['class_cov_count'])


def _to_builtin(v):
    """Convert numpy scalars and arrays to Python values for JSON."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


class Condition:
    """ Class representing a Rule Condition.

    A condition is an evaluation of an operator with a value. The operator
    could be any of the ones contained in op_dict = {'eq': '=', 'gt': '>',
    'lt': '<', 'ge': '≥', 'le': '≤', 'ne': '!='}

    """

    def __init__(self, att_index, op, value, att_name=None):
        self.att_index = int(att_index)
        if att_name is None:
            self.att_name = 'att_' + str(att_index)
        else:
            self.att_name = att_name
        self.op = op
        self.value = float(value)
        self.str = f'({self.att_name} {op_dict[self.op.__name__]} ' \
                   f'{self.value:.{3}f})'

    def __str__(self, digits=3):
        return f'({self.att_name} {op_dict[self.op.__name__]} ' \
               f'{self.value:.{digits}f})'

    def __repr__(self):
        return self.str

    def __eq__(self, other):
        if isinstance(other, Condition):
            if hash(self) == hash(other):
                return True
            if self.att_index != other.att_index:
                return False
            if self.op != other.op:
                return False
            return self.value == other.value
        return False

    def __lt__(self, other):
        if isinstance(other, Condition):
            if hash(self) == hash(other):
                return False
            else:
                return self.att_name < other.att_name
        return False

    def __gt__(self, other):
        if isinstance(other, Condition):
            if hash(self) == hash(other):
                return False
            else:
                return self.att_name > other.att_name
        return False

    def __hash__(self):
        return hash((self.att_index, self.op, self.value))

    def satisfies(self, value):
        """ Evaluates if the condition is satisfied or not using the provided
        value.

        :param value: int
            The value used for evaluating the condition

        :return: boolean
             True if the condition is satisfied and False otherwise
        """
        return self.op(value, self.value)

    def satisfies_array(self, arr):
        """ Evaluates if the condition is satisfied or not for all the
        records in the provided array.

        It applies the operator to the values in arr of the column equal to
        the index of the attribute of this condition and returns an array of
        bool

        Parameters
        ----------
        arr : array-like, shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        array of booleans
            Array of booleans denoting if the condition was satisfied on each
            of the elements of arr
        """
        return self.op(arr[:, self.att_index], self.value)
