""" Supporting classes for handling rulesets, rules and conditions for RuleCOSI

"""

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

        :param  X : array-like, shape (n_samples, n_features)
            The input samples.
        :param y_true: array-like, shape (n_samples,)
            The real target value
        :param metric: string or func, default='f1'
           Metric that is computed for this RuleSet. Other accepted measures
           are:
         - 'f1' for F-measure
         - 'roc_auc' for AUC under the ROC curve
         - 'accuracy' for Accuracy
         - if func you can use the a function returned from create_metric
         from skelarn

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

        :param y_pred: array_like, shape (n_samples
            Predictions of the ruleset
        :param  X : array-like, shape (n_samples, n_features)
            The input samples.
        :param y_true: array-like, shape (n_samples,)
            The real target value
        :param metric: string, default='f1'
           Metric that is computed for this RuleSet. Other accepted measures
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

        :param metric: string, default='f1'
            Other accepted measures are:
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

        :param  X : array-like, shape (n_samples, n_features)
            The input samples.
        :param y_true: array-like, shape (n_samples,)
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
        #return np.ravel(self._predict(X)[0])

    def predict_proba(self, X):
        """ Make probability predictions for the input values in X.

         :param X: X : array-like, shape (n_samples, n_features)
             The input samples.

         :return:  ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples.

         """
        return self._predict(X, proba=True, inference_mode=self.inference_mode)[0]
        #return self._predict(X, proba=True)[0]

    #def _predict(self, X, proba=False):
    def _predict(self, X, proba=False, inference_mode="decision_list"):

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

            covered_mask = np.zeros((X.shape[0],),
                                    dtype=bool)  # records the records that are
            # already covered by some rule
            for i, rule in enumerate(self.rules):
                r_pred, r_mask = rule.predict(X, proba=proba)
                # update the covered_mask with the records covered by this rule
                remaining_covered_mask = ~covered_mask & r_mask
                # and then update the predictions of the remaining uncovered cases
                # with the covered records of this rule
                prediction[remaining_covered_mask] = r_pred[remaining_covered_mask]
                covered_mask = covered_mask | r_mask
                if covered_mask.sum() == X.shape[0]:
                    break

            return prediction, covered_mask
        if inference_mode != "aggregate":
            raise ValueError(f"Unknown inference_mode: {inference_mode}")

            # --- aggregate mode ---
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
                r_pred, r_mask = r.predict(X, proba=True)
                if r_mask.any():
                    proba_sum[r_mask] += r_pred[r_mask]
                    fired_any[r_mask] = True

            # if no rules fired: fall back to default if present else uniform
            if default_rule is not None:
                d_pred, _ = default_rule.predict(X, proba=True)
                proba_sum[~fired_any] = d_pred[~fired_any]
            else:
                proba_sum[~fired_any] = 1.0 / K

            # normalize rows (since we’re summing distributions)
            row_sums = proba_sum.sum(axis=1, keepdims=True)
            row_sums[row_sums <= 0] = 1.0
            proba_sum = proba_sum / row_sums
            return proba_sum, (fired_any if default_rule is None else np.ones_like(fired_any, dtype=bool))

        # class prediction from aggregate proba
        proba_pred, covered = self._predict(X, proba=True, inference_mode="aggregate")
        y_idx = np.argmax(proba_pred, axis=1)
        y_hat = self.classes[y_idx]
        # shape consistency with your existing y_shape handling
        if self.y_shape == 1:
            y_hat = y_hat.reshape((n, 1)).astype(self.class_type)
        return y_hat, covered


    def print_rules(self, return_object=None, heuristics_digits=4,
                    condition_digits=3):
        """ Print the rules in a string format. It can also return an object
        containing the rules and its heuristics

        :param return_object: string, default=None
            Indicates if the rules should be returned in an object. Possible
            values are:
            - 'string': it returns a string containing the rules in a readable
               format
            - 'dataframe': returns a :class:`pandas.DataFrame` object containing
               the rules
            - 'dict': returns a dictionary object containing the rules

        :param heuristics_digits: number of decimal digits to be displayed in
        the heuristics of the rules

        :param condition_digits: number of decimal digits to be displayed in the
        conditions of the rules

        :return: str or :class:`pandas.DataFrame`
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

        self.A = conditions  # conditions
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

        if len(self.A) == 0:
            string_repr = '( )'
        else:
            string_repr = ' ˄ '.join(
                sorted([cond[1].str for cond in self.A]))
        string_repr += ' → ' + str(self.y)
        self.str = string_repr

    def __str__(self):
        return self.str

    def update_string_representation(self):
        if len(self.A) == 0:
            string_repr = '( )'
        else:
            string_repr = ' ˄ '.join(
                sorted([cond[1].str for cond in self.A]))
        string_repr += ' → ' + str(self.y)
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

    def predict(self, X, proba=False):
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

        """
        mask = np.ones((X.shape[0]), dtype=bool)

        # apply the and operator to all "satisfies _array" functions of
        # the conditions of this rule
        if len(self.A) > 0:
            mask = reduce(operator.and_,
                          [cond[1].satisfies_array(X) for cond in
                           self.A])
        if proba:
            prediction = np.zeros((X.shape[0], self.class_dist.shape[0]))
            prediction[mask] = self.class_dist
        else:
            prediction = np.zeros((X.shape[0], self.y.shape[0]),
                                  dtype=self.y.dtype)
            prediction[mask] = self.y
        return prediction, mask

    def get_condition(self, att_index):
        """ Returns the condition belonging to the att_index

        :param att_index: int
            The attribute index that wants to be retrieved.

        :return: If the attribute exists, returns the attribute, otherwise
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

    def set_heuristics(self, heuristics_dict, update_dict=True):
        if update_dict:
            self.heuristics_dict = heuristics_dict

        if 'class_dist' in heuristics_dict and heuristics_dict['class_dist'] is not None:
            self.class_dist = np.array(heuristics_dict['class_dist']).reshape((len(self.classes),))

        self.supp = heuristics_dict['supp'][self.class_index]
        self.cov = heuristics_dict['cov']

        # self.conf = heuristics_dict['conf'][self.class_index]
        conf_mean = float(heuristics_dict['conf'][self.class_index])
        self.conf_mean = conf_mean
        if 'conf_lb' in heuristics_dict and heuristics_dict['conf_lb'] is not None:
            self.conf = float(heuristics_dict['conf_lb'][self.class_index])
        else:
            self.conf = conf_mean

        if self.cov > 0:
            self.n_samples = np.array(heuristics_dict['class_cov_count'])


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

        :param arr: array-like, shape (n_samples, n_features)
            The input samples.

        :return: array of booleans Array of booleans denoting if the
        condition was satisfied on each of the elements of arr
        """
        return self.op(arr[:, self.att_index], self.value)
