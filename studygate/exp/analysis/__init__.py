"""Reusable analysis functions any study, explore script or notebook can call (numpy arrays in, plain dicts out).

    from studygate.exp.analysis import neurons as N
    N.rank_separating(acts_a, acts_b, names)      # which neurons separate two conditions
    N.shuffle_null(acts_a, acts_b, n=1000)         # how big the best separation is by chance
    N.top_attribution(scores, names)               # neurons with the largest mean attribution
"""
