"""Calibrated screening for large-scene Sentinel-1 SAR ship detection (LS-SSDD-v1.0).

Code only. The dataset is licensed for research and teaching, with no commercial
use and no redistribution: never ship images, crops, masks, score maps or
prediction caches with this code.

Every frozen number lives in ``sarscreen.rule`` with a pointer to the section of
``ANALYSIS_RULE_v2.md`` (rule version 2.0, Amendment 1) that fixes it.
"""

__version__ = "0.2.0"  # implements rule version 2.0 (0.1.0 implemented version 1.0)
