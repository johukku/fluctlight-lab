import unittest
import numpy as np
from fluctlight.cell_audit import cell_audit


class TestCellAudit(unittest.TestCase):
    def test_revisit_eat_stamp_and_death(self):
        food = np.zeros((16, 16), dtype=np.int32)
        food[8, 9] = food[8, 10] = 3
        out = cell_audit(food, [1, 3, 1, 4, 4, -1], [False, False, True, False, True, True])
        self.assertEqual(out["actual"][0, 3], 0.0)
        self.assertEqual(out["kinds"][0, 5], 3)
        self.assertAlmostEqual(out["shift"][0, 5], 0.2, places=6)
        self.assertAlmostEqual(out["history"][0, 5], 0.2, places=6)
        self.assertEqual(out["kinds"][2, 5], 4)
        self.assertAlmostEqual(out["shift"][2, 5], 0.2, places=6)
        self.assertAlmostEqual(out["history"][2, 5], 1.0, places=6)
        self.assertEqual(out["target_ids"][0, 5], out["target_ids"][2, 5])
        self.assertEqual(out["kinds"][3, 4], 2)
        self.assertEqual(out["actual"][3, 4], 0.0)
        self.assertEqual(out["input_ids"][3, 4], 8 * 16 + 9)
        self.assertEqual(out["target_ids"][3, 4], 4 * 256 + 8 * 16 + 9)
        self.assertEqual(out["target_ids"][4, 4], 4 * 256 + 8 * 16 + 9)
        self.assertTrue(np.all(out["kinds"][5] == -1))
        self.assertTrue(np.all(out["target_ids"][5] == -1))

    def test_wall_stop(self):
        out = cell_audit(np.zeros((16, 16), dtype=np.int32), [0] * 9, [False] * 9)
        self.assertTrue(np.all(out["kinds"][8, :3] == 0))
        self.assertTrue(np.all(out["target_ids"][8, :3] == -1))
        self.assertTrue(np.all(out["shift"][8, :3] == 0.0))
        self.assertEqual(out["target_ids"][8, 4], 8)
        self.assertEqual(out["kinds"][8, 4], 1)
