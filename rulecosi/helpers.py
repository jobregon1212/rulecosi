from rulecosi.rules import RuleSet, Rule, Condition

def total_n_rules(list_of_rulesets):
    """ Returns the total number of rules inside each ruleset on a list of
    :class:`RuleSet`

    :param list_of_rulesets: list of :class:`RuleSet`
    :return: total number of rules
    """
    return sum([len(ruleset.get_rule_list()) for ruleset in list_of_rulesets])


# https://stackoverflow.com/questions/54699105/how-to-count-the-number-of-occurrences-of-a-nested-dictionary-key
def count_keys(dict_, key):
    """ Return the number of times that key occurs in a dictionary and its
    sub dictionaries

    :param dict_: dictionary to be explored
    :param key: key that should be found
    :return: the number of occurrences of the key in _dict
    """
    return (key in dict_) + sum(
        count_keys(v, key) for v in dict_.values() if isinstance(v, dict))
