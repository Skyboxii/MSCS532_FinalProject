"""Correctness tests: every layout and access order must produce the same answer.

Run with:  py -m unittest -v
"""

import math
import unittest

import numpy as np

from locality import access, containers, particles


class ContainerTests(unittest.TestCase):
    def setUp(self):
        self.values = containers.make_values(5000)
        self.expected = math.fsum(self.values)

    def test_linked_list_order_and_length(self):
        for scatter in (False, True):
            lst = containers.LinkedList.from_values(self.values, scatter=scatter)
            self.assertEqual(len(lst), len(self.values))
            self.assertEqual(list(lst), self.values)       # logical order never changes

    def test_scatter_changes_memory_order_only(self):
        ordered = containers.build_pylist(self.values)
        scattered = containers.build_pylist(self.values, scatter=True)
        self.assertEqual(scattered, self.values)                 # same values, same order
        gap_o, near_o = containers.locality_summary(ordered)
        gap_s, near_s = containers.locality_summary(scattered)
        self.assertGreater(near_o, near_s)                        # in-order: mostly same/next line
        self.assertGreater(gap_s, 20 * gap_o)                     # scattered: far apart
        self.assertLess(near_s, 0.1)

    def test_linked_nodes_layout(self):
        # In-order nodes are usually 48 bytes apart.  The allocator may reuse holes left by earlier
        # tests, so only compare the two builds instead of demanding a fixed share.
        gaps = {}
        for scatter in (False, True):
            lst = containers.LinkedList.from_values(self.values, scatter=scatter)
            gaps[scatter], _ = containers.locality_summary(containers.linked_nodes(lst))
        self.assertGreater(gaps[True], 20 * gaps[False])

    def test_all_sums_agree(self):
        sums = [
            containers.sum_linked(containers.LinkedList.from_values(self.values)),
            containers.sum_linked(containers.LinkedList.from_values(self.values, scatter=True)),
            containers.sum_sequence(containers.build_pylist(self.values)),
            containers.sum_sequence(containers.build_pylist(self.values, scatter=True)),
            containers.sum_sequence(containers.build_array(self.values)),
            containers.sum_numpy(containers.build_numpy(self.values)),
        ]
        for s in sums:
            self.assertAlmostEqual(s, self.expected, places=8)

    def test_empty_inputs(self):
        self.assertEqual(containers.sum_linked(containers.LinkedList.from_values([])), 0.0)
        self.assertEqual(containers.sum_sequence(containers.build_array([])), 0.0)
        self.assertEqual(containers.sum_numpy(containers.build_numpy([])), 0.0)


class ParticleTests(unittest.TestCase):
    def test_four_layouts_give_identical_positions(self):
        state = particles.random_state(1000)
        aos = particles.make_aos_objects(state)
        soal = particles.ParticlesSoALists(state)
        aosn = particles.make_aos_numpy(state)
        soan = particles.ParticlesSoA(state)
        for _ in range(5):
            particles.step_aos_objects(aos, 0.01)
            particles.step_soa_lists(soal, 0.01)
            particles.step_aos_numpy(aosn, 0.01)
            particles.step_soa_numpy(soan, 0.01)
        ref = particles.positions(aos)
        for other in (soal, aosn, soan):
            got = particles.positions(other)
            for a, b in zip(ref, got):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_step_moves_by_velocity(self):
        state = particles.random_state(10)
        soan = particles.ParticlesSoA(state)
        particles.step_soa_numpy(soan, 0.5)
        np.testing.assert_allclose(soan.x, np.array(state["x"]) + 0.5 * np.array(state["vx"]))

    def test_aos_record_size(self):
        self.assertEqual(particles.AOS_DTYPE.itemsize, 72)     # 9 fields x 8 bytes
        arr = particles.make_aos_numpy(particles.random_state(4))
        self.assertEqual(arr["x"].strides, (72,))               # a field is a strided view

    def test_untouched_fields_unchanged(self):
        state = particles.random_state(50)
        soan = particles.ParticlesSoA(state)
        particles.step_soa_numpy(soan, 1.0)
        np.testing.assert_array_equal(soan.mass, state["mass"])
        np.testing.assert_array_equal(soan.pid, state["pid"])


class AccessTests(unittest.TestCase):
    def test_indices_are_permutations(self):
        for pattern in ("sequential", "random"):
            idx = access.make_indices(1000, pattern)
            np.testing.assert_array_equal(np.sort(idx), np.arange(1000))
        self.assertFalse(np.array_equal(access.make_indices(1000, "random"), np.arange(1000)))
        with self.assertRaises(ValueError):
            access.make_indices(10, "diagonal")

    def test_gather_sum_independent_of_order(self):
        data = np.random.default_rng(0).random(4096)
        s1 = access.gather_sum(data, access.make_indices(4096, "sequential"))
        s2 = access.gather_sum(data, access.make_indices(4096, "random"))
        self.assertAlmostEqual(s1, s2, places=9)

    def test_row_and_column_sums(self):
        mat = np.arange(12, dtype=np.float64).reshape(3, 4)
        self.assertEqual(access.row_sums(mat), [6.0, 22.0, 38.0])
        self.assertEqual(access.column_sums(mat), [12.0, 15.0, 18.0, 21.0])
        self.assertAlmostEqual(sum(access.row_sums(mat)), sum(access.column_sums(mat)))


if __name__ == "__main__":
    unittest.main()
