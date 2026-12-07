"""Offline augmentation: writes extra labelled copies into the train split."""
from .ops import OPS, ORDER, OpContext  # noqa: F401
from .pipeline import (  # noqa: F401
    AugmentConfig, OpSetting, aug_yaml, augment_dataset, augment_one, base_dataset, remove_augmented,
    stale_reason,
)
