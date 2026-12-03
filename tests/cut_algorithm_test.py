from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
from mantid.api import AnalysisDataService
from mantid.dataobjects import MDHistoWorkspace

from mslice.models.axis import Axis
from mslice.models.cut.cut_algorithm import Cut, compute_cut
from tests.testhelpers.workspace_creator import (
    create_md_workspace,
    create_simulation_workspace,
)


class MockProperty:
    def __init__(self, return_value):
        self._return_value = return_value

    @property
    def value(self):
        return self._return_value


class CutAlgorithmTest(TestCase):
    def setUp(self):
        self.e_axis = Axis("DeltaE", -10, 15, 1)
        self.q_axis = Axis("|Q|", 0.1, 3.1, 0.1)
        self.theta_axis = Axis("2Theta", -10, 15, 1)

    def tearDown(self) -> None:
        AnalysisDataService.clear(True)

    def xtest_that_compute_cut_returns_a_result_with_the_expected_size_for_normalized_psd_rebin_data(
        self,
    ):
        normalized = True
        algorithm = "Rebin"

        cut = self._test_psd_cut(normalized, algorithm)
        self.assertAlmostEqual(np.nanmax(cut.getSignalArray()), 10623.719, 3)

    def test_that_compute_cut_returns_a_result_with_the_expected_size_for_normalized_non_psd_rebin_data(
        self,
    ):
        normalized = True
        algorithm = "Rebin"

        self._test_non_psd_cut(normalized, algorithm)

    def xtest_that_compute_cut_returns_the_expected_size_for_psd_rebin_data(self):
        normalized = False
        algorithm = "Rebin"

        cut = self._test_psd_cut(normalized, algorithm)
        self.assertAlmostEqual(np.nanmax(cut.getSignalArray()), 10729.887, 3)

    def test_that_compute_cut_returns_the_expected_size_for_non_psd_rebin_data(self):
        normalized = False
        algorithm = "Rebin"

        self._test_non_psd_cut(normalized, algorithm)

    def xtest_that_compute_cut_returns_a_result_with_the_expected_size_for_normalized_psd_integration_data(
        self,
    ):
        normalized = True
        algorithm = "Integration"

        cut = self._test_psd_cut(normalized, algorithm)
        self.assertAlmostEqual(np.nanmax(cut.getSignalArray()), 10680.995, 3)

    def test_that_compute_cut_returns_a_result_with_the_expected_size_for_normalized_non_psd_integration_data(
        self,
    ):
        normalized = True
        algorithm = "Integration"

        self._test_non_psd_cut(normalized, algorithm)

    def xtest_that_compute_cut_returns_the_expected_size_for_psd_integration_data(self):
        normalized = False
        algorithm = "Integration"

        cut = self._test_psd_cut(normalized, algorithm)
        self.assertAlmostEqual(np.nanmax(cut.getSignalArray()), 64379.322, 3)

    def test_that_compute_cut_returns_the_expected_size_for_non_psd_integration_data(
        self,
    ):
        normalized = False
        algorithm = "Integration"

        self._test_non_psd_cut(normalized, algorithm)

    def test_that_compute_cut_returns_the_expected_size_for_a_rebin_cut_axis_in_units_of_2theta(
        self,
    ):
        non_psd_workspace = create_simulation_workspace(
            "Direct", "non_psd_ws", psd=False
        )

        cut = compute_cut(
            non_psd_workspace.raw_ws,
            self.theta_axis,
            self.e_axis,
            "Direct",
            False,
            False,
            "Rebin",
        )

        self.assertTrue(isinstance(cut, MDHistoWorkspace))
        self.assertEqual(cut.getSignalArray().shape, (25,))
        self.assertEqual(cut.getErrorSquaredArray().shape, (25,))

    # The workspace from create_simulation_workspace only has data for -0.15 <= DeltaE <= 0.15
    # meV, and MARI's detectors cover 2Theta from about 3 to 135 degrees, which limits |Q| to
    # below about 2.2 A^-1 at Ei = 3 meV. The "partial" integration ranges below extend
    # beyond these limits, the "covered" ones do not.

    def test_integration_cut_in_2theta_excludes_bins_partially_covered_in_energy(self):
        self._assert_partially_covered_bins_are_excluded(
            cut_axis=Axis("2Theta", 20, 60, 5),
            covered=Axis("DeltaE", -0.1, 0.1, 0.2),
            partial=Axis("DeltaE", -0.1, 0.3, 0.4),
        )

    def test_integration_cut_in_q_excludes_bins_partially_covered_in_energy(self):
        self._assert_partially_covered_bins_are_excluded(
            cut_axis=Axis("|Q|", 0.5, 2.0, 0.1),
            covered=Axis("DeltaE", -0.1, 0.1, 0.2),
            partial=Axis("DeltaE", -0.1, 0.3, 0.4),
        )

    def test_integration_cut_in_energy_excludes_bins_partially_covered_in_2theta(self):
        self._assert_partially_covered_bins_are_excluded(
            cut_axis=Axis("DeltaE", -0.1, 0.1, 0.02),
            covered=Axis("2Theta", 20, 40, 20),
            partial=Axis("2Theta", 100, 170, 70),
        )

    def test_integration_cut_in_energy_excludes_bins_partially_covered_in_q(self):
        self._assert_partially_covered_bins_are_excluded(
            cut_axis=Axis("DeltaE", -0.1, 0.1, 0.02),
            covered=Axis("|Q|", 0.5, 1.0, 0.5),
            partial=Axis("|Q|", 1.5, 3.0, 1.5),
        )

    def test_exclude_partial_bins_has_no_effect_on_rebin_cuts(self):
        kept = self._non_psd_cut_signal(
            Axis("|Q|", 0.5, 2.0, 0.1), Axis("DeltaE", -0.1, 0.3, 0.4), "Rebin", False
        )
        excluded = self._non_psd_cut_signal(
            Axis("|Q|", 0.5, 2.0, 0.1), Axis("DeltaE", -0.1, 0.3, 0.4), "Rebin", True
        )
        np.testing.assert_array_equal(kept, excluded)

    @patch("mslice.models.cut.cut_algorithm.PythonAlgorithm.declareProperty")
    def test_PyInit_will_not_cause_any_errors(self, mock_declare_property):
        cut_algo = Cut()
        cut_algo.PyInit()

        self.assertEqual(mock_declare_property.call_count, 9)

    @patch("mslice.models.cut.cut_algorithm.PythonAlgorithm.setProperty")
    @patch("mslice.models.cut.cut_algorithm.PythonAlgorithm.getProperty")
    @patch("mslice.models.cut.cut_algorithm.compute_cut")
    def test_PyExec_will_execute_the_compute_cut_function(
        self, mock_compute_cut, mock_get_property, mock_set_property
    ):
        q_axis = {
            "units": MockProperty("|Q|"),
            "start": MockProperty(0.1),
            "end": MockProperty(3.1),
            "step": MockProperty(0.1),
            "e_unit": MockProperty("meV"),
        }
        e_axis = {
            "units": MockProperty("DeltaE"),
            "start": MockProperty(-10),
            "end": MockProperty(15),
            "step": MockProperty(1),
            "e_unit": MockProperty("DeltaE"),
        }
        mock_get_property.side_effect = [
            MockProperty("md_ws"),
            MockProperty(q_axis),
            MockProperty(e_axis),
            MockProperty("Direct"),
            MockProperty(True),
            MockProperty(False),
            MockProperty("Rebin"),
            MockProperty(True),
        ]
        mock_compute_cut.return_value = MagicMock()

        cut_algo = Cut()
        cut_algo.PyExec()

        mock_compute_cut.assert_called_once()
        mock_set_property.assert_called_with(
            "OutputWorkspace", mock_compute_cut.return_value
        )

    def _assert_partially_covered_bins_are_excluded(self, cut_axis, covered, partial):
        def cut(integration_axis, exclude_partial_bins):
            # compute_cut may modify the axes, so pass copies
            return self._non_psd_cut_signal(
                _copy_axis(cut_axis),
                _copy_axis(integration_axis),
                "Integration",
                exclude_partial_bins,
            )

        covered_excluded = cut(covered, True)
        covered_kept = cut(covered, False)
        partial_excluded = cut(partial, True)
        partial_kept = cut(partial, False)

        has_data = np.isfinite(covered_excluded)
        self.assertTrue(np.any(has_data))
        # Fully covered bins are not changed by the option
        np.testing.assert_allclose(covered_excluded[has_data], covered_kept[has_data])
        # Partially covered bins are NaN by default, and kept on request
        self.assertTrue(np.all(np.isnan(partial_excluded)))
        self.assertTrue(np.all(np.isfinite(partial_kept[has_data])))

    def _non_psd_cut_signal(
        self, cut_axis, integration_axis, algorithm, exclude_partial_bins
    ):
        non_psd_workspace = create_simulation_workspace(
            "Direct", "non_psd_ws", psd=False
        )
        cut = compute_cut(
            non_psd_workspace.raw_ws,
            cut_axis,
            integration_axis,
            "Direct",
            False,
            False,
            algorithm,
            exclude_partial_bins,
        )
        return np.asarray(cut.getSignalArray()).ravel()

    def _test_psd_cut(self, normalized: bool, algorithm: str):
        psd_workspace = create_md_workspace(2, "md_ws")

        cut = compute_cut(
            psd_workspace,
            self.q_axis,
            self.e_axis,
            "Direct",
            True,
            normalized,
            algorithm,
        )

        self.assertTrue(isinstance(cut, MDHistoWorkspace))
        self.assertEqual(cut.getSignalArray().shape, (1, 30))
        self.assertEqual(cut.getErrorSquaredArray().shape, (1, 30))
        return cut

    def _test_non_psd_cut(self, normalized: bool, algorithm: str):
        non_psd_workspace = create_simulation_workspace(
            "Direct", "non_psd_ws", psd=False
        )

        cut = compute_cut(
            non_psd_workspace.raw_ws,
            self.q_axis,
            self.e_axis,
            "Direct",
            False,
            normalized,
            algorithm,
        )

        self.assertTrue(isinstance(cut, MDHistoWorkspace))
        self.assertEqual(cut.getSignalArray().shape, (30,))
        self.assertEqual(cut.getErrorSquaredArray().shape, (30,))


def _copy_axis(axis):
    return Axis(axis.units, axis.start, axis.end, axis.step, axis.e_unit)
