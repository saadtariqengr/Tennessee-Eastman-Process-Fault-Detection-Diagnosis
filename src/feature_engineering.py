"""Feature engineering helpers.

The only engineered features in this project are causal rolling means (see
preprocessing.add_rolling_features). They are optional (--rolling N in main.py)
because they make each row depend on a short history, which is closer to how a
monitoring system would see the process, but they also double the feature count.
This module re-exports the helper and adds a short description function that is
used in the report.
"""
from .preprocessing import add_rolling_features, feature_columns  # noqa: F401


def describe_features(features):
    base = [f for f in features if "_rm" not in f]
    rolled = [f for f in features if "_rm" in f]
    text = f"{len(base)} raw process variables (41 xmeas, 11 xmv)"
    if rolled:
        text += f" plus {len(rolled)} causal rolling-mean features"
    return text
