# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# From facebookresearch/sscd-copy-detection 9590266, sscd/datasets/copydays.py; type hints added.
"""Copydays average precision as SSCD computes it."""

from __future__ import annotations

from collections.abc import Sequence


def score_ap_from_ranks_1(ranks: Sequence[int], nres: int) -> float:
    """Compute the average precision of one search.

    ranks = ordered list of ranks of true positives
    nres  = total number of positives in dataset
    """
    # accumulate trapezoids in PR-plot
    ap = 0.0

    # All have an x-size of:
    recall_step = 1.0 / nres

    for ntp, rank in enumerate(ranks):
        # y-size on left side of trapezoid:
        # ntp = nb of true positives so far
        # rank = nb of retrieved items so far
        precision_0 = 1.0 if rank == 0 else ntp / float(rank)

        # y-size on right side of trapezoid:
        # ntp and rank are increased by one
        precision_1 = (ntp + 1) / float(rank + 1)

        ap += (precision_1 + precision_0) * recall_step / 2.0

    return ap
