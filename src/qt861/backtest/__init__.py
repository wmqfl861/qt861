"""Replays of the archive and the evaluation of their signals (plan, stage 4).

* :mod:`.replay`   runs the live pipeline over history, decision by decision, with the
  models and rules of a clean-window or a full-history replay;
* :mod:`.returns`  forward returns after each decision, price baselines and market regimes;
* :mod:`.metrics`  rank IC with Newey-West t-statistics, stability, event study, hit rates,
  the increment over the price baselines, and a simple cost-aware strategy;
* :mod:`.report`   puts it together as a Chinese Markdown report plus a JSON file.
"""
