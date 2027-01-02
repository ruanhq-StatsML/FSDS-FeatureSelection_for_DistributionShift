"""Small in-memory generator checks. No estimators, training or permutation tests."""
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import catalog, generate
from ._core import V


def sample(name, **kw):
    return generate(name, n=16, n_train=14, seed=73, **kw)


class GeneratorContract(unittest.TestCase):
    def test_registry_is_disjoint(self):
        rows = catalog()
        self.assertEqual(len(rows), len(set(row["name"].casefold() for row in rows)))
        for row in rows:
            self.assertEqual(row["api"], "generate")
            if row["shift_type"] == "ConceptDrift":
                self.assertEqual(row["input_transform"], "identity")
            if row["shift_type"] == "CovariateShift":
                self.assertEqual(row["conditional_change"], "none")
        self.assertEqual({r["name"] for r in catalog("CovariateShift", "linear")},
                         {"cs_linear", "cs_quadratic"})

    def test_group_is_nested_and_noise_is_paired(self):
        for family in ("rewiring", "subgroup_reversal"):
            iid = sample(family, q=0)
            part = sample(family, q=.5)
            full = sample(family, q=1)
            self.assertFalse(iid.group.any())
            self.assertTrue(full.group.all())
            self.assertEqual(iid.metadata["shift_type"], "Null")
            self.assertEqual(iid.X_train.shape, (14, 20))
            self.assertEqual(part.X.shape, (32, 20))
            self.assertEqual(part.split()[1][1].shape, (16,))
            assert_array_equal(part.group, part.X[:, 4] > 0.)
            for key in ("X_train", "y_train", "X", "domain", "eps", "f0"):
                assert_array_equal(getattr(part, key), getattr(iid, key))
                assert_array_equal(getattr(part, key), getattr(full, key))
            changed = part.group & (part.domain == 1)
            assert_array_equal(part.y[~changed], iid.y[~changed])
            assert_array_equal(part.y[changed], full.y[changed])
            assert_allclose(part.y, np.where(part.domain, part.f1, part.f0) + part.eps)
            self.assertAlmostEqual(part.metadata["rms_reference"]**2,
                                   V if family == "rewiring" else 8.)

    def test_interaction_endpoints(self):
        wire = sample("rewiring", q=1)
        rev = sample("subgroup_reversal", q=1)
        u, v, w, z = wire.X[:, :4].T
        assert_array_equal(wire.X, rev.X)
        assert_allclose(wire.f0, np.sqrt(V/2) * (u*v + w*z))
        assert_allclose(wire.f1, np.sqrt(V/2) * (u*w + v*z))
        assert_allclose(rev.f0, np.sqrt((V-4)/2) * (u+v) + 2*u*v)
        assert_allclose(rev.f1, rev.f0 - 4*u*v)

    def test_pure_input_and_mixed(self):
        base = sample("nonlinear", delta=0)
        ctrl = sample("cs_only")
        paired = sample("mixed", delta=0)
        both = sample("mixed", delta=2, pattern="dense")
        self.assertEqual(paired.metadata["shift_type"], "CovariateShift")
        self.assertEqual(both.metadata["shift_type"], "Mixed")
        assert_array_equal(ctrl.X, both.X)
        assert_array_equal(ctrl.y, paired.y)
        assert_array_equal(ctrl.f0, ctrl.f1)
        assert_array_equal(ctrl.y_train, base.y_train)
        assert_array_equal(ctrl.eps, base.eps)
        assert_array_equal(both.split()[0][1], base.split()[0][1])
        only_mean = sample("mixed", gamma=0, delta=2, pattern="dense")
        self.assertEqual(only_mean.metadata["shift_type"], "ConceptDrift")
        assert_array_equal(only_mean.y, sample("nonlinear", delta=2, pattern="dense").y)
        assert_array_equal(sample("mixed", gamma=0, delta=0).y, base.y)

    def test_controls_fix_the_response(self):
        for entry in catalog("CovariateShift"):
            name = entry["name"]
            with self.subTest(name=name):
                base = sample(name, gamma=0)
                shift = sample(name, gamma=1)
                self.assertEqual(base.metadata["shift_type"], "Null")
                self.assertEqual(shift.metadata["shift_type"], "CovariateShift")
                assert_array_equal(base.X_train, shift.X_train)
                assert_array_equal(base.y_train, shift.y_train)
                assert_array_equal(base.eps, shift.eps)
                assert_array_equal(shift.f0, shift.f1)
                assert_array_equal(base.split()[0][0], shift.split()[0][0])
                self.assertFalse(np.allclose(base.split()[1][0], shift.split()[1][0]))

    def test_optional_mechanisms(self):
        third = sample("higher_order", q=1)
        sub = sample("modality_substitution", q=1)
        rotated = sample("phase_shift", phi=math.pi)
        assert_allclose(third.f0, -third.f1)
        assert_allclose(sub.f1, np.sqrt(V) * sub.X[:, 0] * sub.X[:, 2])
        assert_allclose(rotated.f0, -rotated.f1, atol=1e-12)
        self.assertEqual(sample("phase_shift", phi=2*math.pi).metadata["shift_type"], "Null")

    def test_bad_inputs_fail_loudly(self):
        for name, settings in (("rewiring", dict(q=2)), ("rewiring", dict(delta=4)),
                               ("nonlinear", dict(pattern="other")),
                               ("cs_scale", dict(gamma=np.inf)), ("absent", {})):
            with self.assertRaises(ValueError):
                sample(name, **settings)


if __name__ == "__main__":
    unittest.main()
