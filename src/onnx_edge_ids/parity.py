#!/usr/bin/env python
"""Label comparison for the release gate, with exact score ties set apart.

A label difference where both runtimes put P(class 1) within the tie band of one half depends only
on summation order, so it is reported as indeterminate; every other difference fails.
"""

import numpy as np


def p_class1(preds, confidences):
    """P(class 1) from a binary engine's predicted label and its confidence."""
    preds = np.asarray(preds)
    conf = np.asarray(confidences, dtype=np.float64)
    return np.where(preds == 1, conf, 1.0 - conf)


def split_label_disagreements(pred_a, conf_a, pred_b, conf_b, band=0.0):
    """Boolean masks (failing, indeterminate) over rows whose labels differ.

    With ``band`` 0 every label difference fails, the gate's default.
    """
    differ = np.asarray(pred_a) != np.asarray(pred_b)
    if band <= 0:
        return differ, np.zeros_like(differ)
    tie = (np.abs(p_class1(pred_a, conf_a) - 0.5) <= band) & (np.abs(p_class1(pred_b, conf_b) - 0.5) <= band)
    return differ & ~tie, differ & tie
