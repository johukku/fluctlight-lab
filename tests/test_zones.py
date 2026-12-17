"""Counterexamples for held-out progress, choice boundaries and death."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import numpy as np
from fluctlight.models import zones
from fluctlight.zone_reference import check_zones

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)


def forced(mode="progress", ecology="equal", gate=1, sign=1, n=12):
    roles = np.array([[0,1,2]],np.int32)
    marks = np.ones((1,n),np.int32)
    outcomes = np.tile(np.array([0,sign,-1],np.int32),(1,n,1))
    outcomes[0,0,2] = 1
    noise = np.zeros((1,n,4),np.float32)
    noise[:,:,gate] = 80.
    noise[:,:,3] = -80.
    args = roles, marks, outcomes, noise
    r = jax.device_get(jax.vmap(lambda *a: zones.rollout(*a,ecology,mode))(*args))
    check_zones(*args,ecology,mode,r)
    return r,args


class Zones(unittest.TestCase):
    def test_distinct_transitions_and_no_leak(self):
        plus,args = forced()
        minus,_ = forced(sign=-1)
        for k in ("gate","side","weights","theta","progress"):
            np.testing.assert_array_equal(plus[k][:,0],minus[k][:,0])
        np.testing.assert_array_equal(plus["held"][0,:,1],1)
        np.testing.assert_array_equal(plus["theta"][0,:3,1],[0,.25,.4375])
        np.testing.assert_array_equal(plus["progress"][0,:2],[0,.4375])
        for k in ("body","theta","held","progress","gate","weights"):
            bad = {**plus,k:plus[k]+1}
            with self.assertRaises((ValueError,AssertionError)):
                check_zones(*args,"equal","progress",bad)

    def test_noise_regression_signed_and_off_predicts(self):
        on,_ = forced(gate=2)
        off,_ = forced(mode="off",gate=2)
        self.assertLess(on["progress"][0,1],0.)
        for k in ("side","theta","held","progress","error"):
            np.testing.assert_array_equal(on[k],off[k])
        self.assertFalse(np.array_equal(on["weights"],off["weights"]))

    def test_matched_stock_random_policy_and_death(self):
        k,_ = forced(mode="fixed",ecology="risk",gate=0)
        np.testing.assert_array_equal(k["body"],6.)
        np.testing.assert_array_equal(k["weights"],0)
        np.testing.assert_array_equal(k["error"],0)
        u,_ = forced(ecology="risk")
        np.testing.assert_array_equal(u["spent"][0,7:], [.125,0.,0.,0.,0.])
        np.testing.assert_array_equal(u["side"][0,7:],-1)
        np.testing.assert_array_equal(u["gate"][0,8:],-1)
        np.testing.assert_array_equal(u["visits"][0,7:,1],7)
        np.testing.assert_array_equal(u["body"][0,7:],0.)
