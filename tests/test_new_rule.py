"""Experiment 16. Selection cannot depend on an unobserved rule."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import numpy as np
from fluctlight.models import zones
from fluctlight.rule_reference import check_rules

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)


def forced(name, code=1, length=6):
    roles = np.array([[0,1,2]], np.int32)
    marks = np.ones((1, length), np.int32)
    labels = np.tile(np.array([0,1,-1], np.int32), (1,length,1))
    labels[:,length//2:,0] = code
    noise = np.zeros((1,length,4), np.float32)
    noise[:,:,0] = 70.
    noise[:,:,3] = -70.
    args = roles, marks, labels, noise
    mode = name if name in ("off", "fixed") else "progress"
    schedule = "recent" if mode != "progress" else name
    r = jax.device_get(jax.vmap(
        lambda *a: zones.rollout(*a,"equal",mode,schedule=schedule))(*args))
    err = check_rules(*args, name, r)
    if err > 5e-5:
        raise AssertionError(err)
    return args, r


class NewRule(unittest.TestCase):
    def test_same_training_opposite_progress(self):
        # Visit four trains on the new regime with a stale held-out zero.
        _, a = forced("recent")
        _, b = forced("sparse")
        np.testing.assert_array_equal(a["theta"], b["theta"])
        np.testing.assert_array_equal(a["theta"][0,:,0], [0,0,0,.25,.25,.4375])
        np.testing.assert_array_equal(a["held"][0,:,0], [0,0,0,0,1,1])
        np.testing.assert_array_equal(b["held"], 0)
        self.assertEqual(a["progress"][0,3], -.0625)
        self.assertEqual(a["progress"][0,4], 0)
        self.assertEqual(a["change"][0,4], .5)
        self.assertGreater(a["progress"][0,5], 0)
        self.assertLess(b["progress"][0,5], 0)
        for r in (a,b):
            np.testing.assert_array_equal(np.diff(r["loss"], axis=1, prepend=0.),
                                          r["change"]-r["progress"])

    def test_held_out_data_never_trains(self):
        _, a = forced("recent", length=256)
        _, b = forced("recent", code=0, length=256)
        for k in ("weights","gate","side","trace","progress","theta","probs"):
            np.testing.assert_array_equal(a[k][:,:129],b[k][:,:129])
        self.assertEqual(a["held"][0,128,0],1)
        self.assertEqual(a["theta"][0,128,0],0)
        self.assertGreater(a["progress"][0,129],0)
        self.assertEqual(a["food_total"][0,-1],1440)
        self.assertTrue(a["alive"].all())

    def test_knockouts_and_original_update(self):
        _, off = forced("off")
        _, same = forced("off",code=0)
        _, fixed = forced("fixed")
        _, first = forced("first")
        np.testing.assert_array_equal(off["weights"],same["weights"])
        self.assertGreater(off["theta"][0,-1,0],0)
        np.testing.assert_array_equal(fixed["weights"],0)
        np.testing.assert_array_equal(first["theta"][0,:,0],[0,0,0,.25,.4375,.578125])
        self.assertLess(first["progress"][0,4],0)

    def test_detect_corruption(self):
        args, r = forced("recent")
        for key in ("gate","side","seen","theta","progress","change","weights","food_total","probs"):
            bad = dict(r)
            bad[key] = r[key].copy()
            bad[key][0,-1] += 1
            with self.subTest(key=key), self.assertRaises((AssertionError, ValueError, IndexError)):
                if check_rules(*args, "recent", bad) > 5e-5:
                    raise AssertionError("transition mismatch")

    def test_unknown_schedule(self):
        with self.assertRaises(ValueError):
            zones.validation(1,"unknown")
