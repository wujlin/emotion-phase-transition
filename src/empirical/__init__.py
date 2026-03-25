"""
Empirical validation module.

Phase 5 uses Weibo Long-COVID data to evaluate the model predictions through:
- text classification (emotion H/M/L and risk risk/norisk),
- user-type mapping (mainstream/wemedia/public),
- time-series aggregation (X_H, X_M, X_L, a, Q), and
- hypothesis tests linking activity to jump signatures.

Core hypotheses
---------------
- H1: higher Activity (a = 1 - X_M) is associated with steeper emotional change.
- H2: higher r_proxy (greater we-media share) is associated with higher volatility.
- H3: r_proxy × a has an interaction effect, making high-r_proxy and high-a
  regimes more fragile.
- H4: critical slowing-down signals (AC1, variance) appear before jumps.
"""

# Lazy imports avoid circular dependencies and unnecessary heavyweight loading.
def __getattr__(name):
    if name == "LLMAnnotator":
        from .llm_annotator import LLMAnnotator
        return LLMAnnotator
    elif name == "EmotionClassifier":
        from .classifier import EmotionClassifier
        return EmotionClassifier
    elif name == "aggregate_time_series":
        from .time_series import aggregate_time_series
        return aggregate_time_series
    elif name == "calculate_jump_metrics":
        from .hypothesis_test import calculate_jump_metrics
        return calculate_jump_metrics
    elif name == "UserTypeMapper":
        from .user_mapper import UserTypeMapper
        return UserTypeMapper
    elif name == "load_topic_dataset":
        from .data_loader import load_topic_dataset
        return load_topic_dataset
    elif name == "preprocess_weibo_text":
        from .text_preprocessor import preprocess_weibo_text
        return preprocess_weibo_text
    elif name == "is_valid_for_annotation":
        from .text_preprocessor import is_valid_for_annotation
        return is_valid_for_annotation
    elif name == "EventClusterer":
        from .clusterer import EventClusterer
        return EventClusterer
    elif name == "TimeCluster":
        from .clusterer import TimeCluster
        return TimeCluster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "LLMAnnotator",
    "EmotionClassifier", 
    "aggregate_time_series",
    "calculate_jump_metrics",
    "UserTypeMapper",
    "load_topic_dataset",
    "preprocess_weibo_text",
    "is_valid_for_annotation",
    "EventClusterer",
    "TimeCluster",
]
