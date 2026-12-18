import unittest
from unittest import mock

import numpy as np
from matplotlib.figure import Figure

from mslice.models.axis import Axis
from mslice.models.slice.slice import Slice
from mslice.plotting.plot_window.interactive_cut import InteractiveCut
from mslice.plotting.plot_window.plot_window import MatplotlibQTCanvas
from mslice.plotting.plot_window.slice_plot import SlicePlot


class InteractiveCutTest(unittest.TestCase):
    @mock.patch("mslice.plotting.plot_window.interactive_cut.RectangleSelector")
    def setUp(self, mock_rect_selector):
        mock_canvas = mock.create_autospec(MatplotlibQTCanvas, instance=True)
        mock_canvas.figure = mock.create_autospec(Figure, instance=True)
        mock_slice_plot = mock.create_autospec(SlicePlot, instance=True)
        mock_slice = mock.create_autospec(Slice, instance=True)
        mock_slice.energy_axis = mock.create_autospec(Axis, instance=True, e_unit="meV")
        mock_slice_plot.get_slice_cache.return_value = mock_slice

        self.interactive_cut = InteractiveCut(mock_slice_plot, mock_canvas, "test_cut")

    @mock.patch("mslice.plotting.plot_window.interactive_cut.get_workspace_handle")
    @mock.patch("mslice.plotting.plot_window.interactive_cut.get_limits")
    def test_get_cut_parameters(self, _mock_get_workspace_handle, _mock_get_limits):

        for horiz, a_start, a_end, i_start, i_end in [
            (np.True_, 1, 3, 2, 4),
            (np.False_, 2, 4, 1, 3),
        ]:
            self.interactive_cut.horizontal = horiz
            ax, integration_start, integration_end = (
                self.interactive_cut.get_cut_parameters((1, 2), (3, 4))
            )

            self.assertEqual(ax.start, a_start)
            self.assertEqual(ax.end, a_end)
            self.assertEqual(integration_start, i_start)
            self.assertEqual(integration_end, i_end)
