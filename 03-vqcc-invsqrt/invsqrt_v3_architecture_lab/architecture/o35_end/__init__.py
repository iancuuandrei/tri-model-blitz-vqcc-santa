# SPDX-License-Identifier: Apache-2.0
"""Optimized m=6, F1=5, F2=1, j=0 Q35 END backend drop-in module."""
from .o35_end import make, M6_J0_Q1, M6_J0_Q2_STUMP, M6_J0_P8

__all__ = ["make", "M6_J0_Q1", "M6_J0_Q2_STUMP", "M6_J0_P8"]
