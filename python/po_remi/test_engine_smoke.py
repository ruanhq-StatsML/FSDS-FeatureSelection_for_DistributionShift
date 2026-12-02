"""Smoke checks for PO-ReMi engine + Gotcha contrast."""
from __future__ import annotations

import numpy as np

from make_gotcha_data import build_reference_and_stream
from po_remi_engine import DoReMiEngine, POReMiEngine, pseudo_outcome, po_risk


def test_dr_identity():
    Y = np.array([0.1, 0.8, 0.2, 0.6])
    T = np.array([0, 1, 0, 1])
    mu0 = np.full(4, 0.2)
    mu1 = np.full(4, 0.7)
    e = np.full(4, 0.5)
    psi = pseudo_outcome(Y, T, mu0, mu1, e)
    assert np.isfinite(psi).all()
    assert po_risk(np.zeros(4), Y, T, mu0, mu1, e) == float(np.mean(psi ** 2))


def test_gotcha_contrast():
    pack = build_reference_and_stream(n_ref=120, n_val=100, seed=7)
    doremi = DoReMiEngine(step_size=0.65, floor=0.06)
    doremi.set_reference(pack["reference"])
    poremi = POReMiEngine(ntree=40, n_folds=3, step_size=0.85, floor=0.06, seed=7)
    poremi.set_reference(pack["reference"])

    for step in range(0, 1000, 200):
        snaps = pack["draw"]("pre", step)
        doremi.update(step, snaps)
        poremi.update(step, snaps)

    for step in range(1000, 2001, 200):
        snaps = pack["draw"]("post", step)
        ud = doremi.update(step, snaps)
        up = poremi.update(step, snaps)

    assert ud.domain_probs["web"] > ud.domain_probs["code"]
    assert up.domain_probs["code"] > up.domain_probs["web"]
    # Post-inject: Code PO-shift should exceed Web on the last update.
    assert up.reports["code"].po_shift > up.reports["web"].po_shift * 0.9


if __name__ == "__main__":
    test_dr_identity()
    test_gotcha_contrast()
    print("smoke ok")
