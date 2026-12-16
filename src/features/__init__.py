"""
Feature Store package for TabDPT.
"""

from src.features.feature_store import (
    RedisFeatureStore,
    deserialize_vector,
    serialize_vector,
)
from src.features.portfolio import (
    add_acquired_product,
    get_acquired_products,
    get_excluded_products,
    regrade_vector,
)

__all__ = [
    "RedisFeatureStore",
    "add_acquired_product",
    "deserialize_vector",
    "get_acquired_products",
    "get_excluded_products",
    "regrade_vector",
    "serialize_vector",
]
