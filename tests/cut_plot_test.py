import unittest
from unittest.mock import ANY, MagicMock, PropertyMock, patch

import numpy as np
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D

from mslice.plotting.plot_window.cut_plot import CutPlot, _gca_sym_log_linear_threshold


class CutPlotTest(unittest.TestCase):
    def setUp(self):
        self.plot_figure = MagicMock()
        self.plot_figure.window = MagicMock()
        self.canvas = MagicMock()
        self.plot_figure.window.canvas = self.canvas
        self.cut_plotter = MagicMock()
        self.axes = MagicMock()
        self.canvas.figure.gca = MagicMock(return_value=self.axes)
        self.cut_plot = CutPlot(self.plot_figure, self.cut_plotter, "workspace")

    def test_that_is_changed_works_correctly(self):
        self.cut_plot.default_options = {}

        self.cut_plot.default_options["y_grid"] = False
        self.cut_plot.y_grid = False
        self.cut_plot.default_options["x_grid"] = False
        self.cut_plot.x_grid = True

        self.assertEqual(self.cut_plot.is_changed("y_grid"), False)
        self.assertEqual(self.cut_plot.is_changed("x_grid"), True)

    def tests_gca_sym_log_linear_threshold(self):
        self.assertEqual(_gca_sym_log_linear_threshold([np.array([20, 60, 12])]), 10)
        self.assertEqual(_gca_sym_log_linear_threshold([np.array([1, 5, 10])]), 1)
        self.assertEqual(_gca_sym_log_linear_threshold([np.array([-1, 5, -10])]), 1)
        self.assertEqual(
            _gca_sym_log_linear_threshold([np.array([300, 500, 1000])]), 100
        )

    @patch.object(CutPlot, "y_log", PropertyMock(return_value=False))
    def test_change_x_scale_linear(self):
        self.axes.set_xscale = MagicMock()
        self.axes.set_yscale = MagicMock()
        self.cut_plot.x_log = False
        self.axes.set_xscale.assert_called_with("linear")
        self.axes.set_yscale.assert_called_with("linear")

    @patch.object(CutPlot, "x_log", PropertyMock(return_value=False))
    def test_change_y_scale_linear(self):
        self.axes.set_xscale = MagicMock()
        self.axes.set_yscale = MagicMock()
        self.cut_plot.y_log = False
        self.axes.set_xscale.assert_called_with("linear")
        self.axes.set_yscale.assert_called_with("linear")

    @patch.object(CutPlot, "y_log", PropertyMock(return_value=False))
    def test_change_x_scale_log(self):
        self.axes.set_xscale = MagicMock()
        self.axes.set_yscale = MagicMock()
        line = MagicMock()
        line.get_xdata = MagicMock(return_value=np.array([20, 60, 12]))
        self.axes.get_lines = MagicMock(return_value=[line])
        self.cut_plot.x_log = True
        self.axes.set_yscale.assert_called_with("linear")
        self.axes.set_xscale.assert_called_once()
        self.axes.set_xscale.assert_called_once_with("symlog", linthresh=10.0)

    @patch.object(CutPlot, "x_log", PropertyMock(return_value=False))
    def test_change_y_scale_log(self):
        self.axes.set_xscale = MagicMock()
        self.axes.set_yscale = MagicMock()
        line = MagicMock()
        line.get_ydata = MagicMock(return_value=np.array([1, 5, 10]))
        self.axes.get_lines = MagicMock(return_value=[line])
        self.cut_plot.update_bragg_peaks = MagicMock()
        self.cut_plot.y_log = True
        self.axes.set_xscale.assert_called_with("linear")
        self.axes.set_yscale.assert_called_once_with("symlog", linthresh=1.0)
        self.cut_plot.update_bragg_peaks.assert_called_once_with(refresh=True)

    @patch("mslice.plotting.plot_window.cut_plot.quick_options")
    def test_line_clicked(self, quick_options_mock):
        line = Line2D([], [])
        self.cut_plot.update_legend = MagicMock()
        self.cut_plot.object_clicked(line)
        quick_options_mock.assert_called_once_with(line, self.cut_plot)
        self.cut_plot.update_legend.assert_called_once()
        self.cut_plot._canvas.draw.assert_called_once()

    @patch("mslice.plotting.plot_window.cut_plot.quick_options")
    def test_object_clicked(self, quick_options_mock):
        text = "some_label"
        self.cut_plot._get_line_index = MagicMock(return_value=2)
        self.cut_plot.update_legend = MagicMock()
        self.cut_plot.object_clicked(text)
        self.cut_plot._get_line_index.assert_not_called()
        quick_options_mock.assert_called_once_with(text, self.cut_plot)
        self.cut_plot.update_legend.assert_called_once()
        self.cut_plot._canvas.draw.assert_called_once()

    @staticmethod
    def _create_errorbar_container(label):
        return ErrorbarContainer(
            (Line2D([], []), (), ()), has_xerr=False, has_yerr=True, label=label
        )

    def test_update_legend_legends_not_shown(self):
        container = self._create_errorbar_container("some_label")
        self.axes.containers = [container]
        self.axes.get_legend_handles_labels = MagicMock(
            return_value=([container], ["some_label"])
        )
        self.cut_plot._legends_shown = False
        self.cut_plot.update_legend()
        self.assertTrue(self.cut_plot._legends_visible[0])
        self.axes.legend.assert_not_called()

    def test_update_legend_legends_shown(self):
        container = self._create_errorbar_container("some_label")
        self.axes.containers = [container]
        self.axes.get_legend_handles_labels = MagicMock(
            return_value=([container], ["some_label"])
        )
        self.cut_plot._legends_shown = True
        self.cut_plot.update_legend()
        self.assertTrue(self.cut_plot._legends_visible[0])
        self.axes.legend.assert_called_with(
            [container], ["some_label"], fontsize=ANY
        )

    def test_update_legend_with_line_data(self):
        line_data = [
            {"shown": True, "legend": 2, "label": "visible_line_data_label"},
            {"shown": True, "legend": 0, "label": "non_visible_line_data_label"},
        ]
        container = self._create_errorbar_container("mock_label")
        another_container = self._create_errorbar_container("another_mock_label")
        self.axes.containers = [container, another_container]
        self.axes.get_legend_handles_labels = MagicMock(
            return_value=(
                [container, another_container],
                ["mock_label", "another_mock_label"],
            )
        )
        self.cut_plot._legends_shown = True

        self.cut_plot.update_legend(line_data)
        self.assertEqual(self.cut_plot._legends_visible, [2, 0])
        self.axes.legend.assert_called_with(
            [container], ["visible_line_data_label"], fontsize=ANY
        )

    def test_update_legend_with_line_data_and_bragg_peak(self):
        # matplotlib returns plain lines (e.g. Bragg peaks) before containers
        line_data = [
            {"shown": True, "legend": True, "label": "changed_label"},
            {"shown": True, "legend": True, "label": "second_label"},
        ]
        container = self._create_errorbar_container("first_label")
        another_container = self._create_errorbar_container("second_label")
        bragg_line = Line2D([], [], label="Aluminium")
        self.axes.containers = [container, another_container]
        self.axes.get_legend_handles_labels = MagicMock(
            return_value=(
                [bragg_line, container, another_container],
                ["Aluminium", "first_label", "second_label"],
            )
        )
        self.cut_plot._legends_shown = True

        self.cut_plot.update_legend(line_data)
        self.axes.legend.assert_called_with(
            [bragg_line, container, another_container],
            ["Aluminium", "changed_label", "second_label"],
            fontsize=ANY,
        )

    def test_update_legend_with_bragg_peak_and_hidden_legend(self):
        container = self._create_errorbar_container("first_label")
        another_container = self._create_errorbar_container("second_label")
        bragg_line = Line2D([], [], label="Aluminium")
        self.axes.containers = [container, another_container]
        self.axes.get_legend_handles_labels = MagicMock(
            return_value=(
                [bragg_line, container, another_container],
                ["Aluminium", "first_label", "second_label"],
            )
        )
        self.cut_plot._legends_visible = [False, True]
        self.cut_plot._legends_shown = True

        self.cut_plot.update_legend()
        self.axes.legend.assert_called_with(
            [bragg_line, another_container],
            ["Aluminium", "second_label"],
            fontsize=ANY,
        )

    def test_waterfall(self):
        self.cut_plot._apply_offset = MagicMock()
        self.cut_plot.update_bragg_peaks = MagicMock()
        self.cut_plot.waterfall = True
        self.cut_plot.waterfall_x = 1
        self.cut_plot.waterfall_y = 2
        self.cut_plot.toggle_waterfall()
        self.cut_plot._apply_offset.assert_called_with(1, 2)
        self.cut_plot.waterfall = False
        self.cut_plot.toggle_waterfall()
        self.cut_plot._apply_offset.assert_called_with(0, 0)
        self.cut_plot.update_bragg_peaks.assert_called_with(refresh=True)

    def test_all_fonts_size(self):
        fonts_config = {
            "title_size": 15,
            "x_range_font_size": 14,
            "y_range_font_size": 13,
            "x_label_size": 12,
            "y_label_size": 11,
        }

        self.cut_plot.all_fonts_size = fonts_config
        self.assertEqual(self.cut_plot.title_size, 15)
        self.assertEqual(self.cut_plot.x_range_font_size, 14)
        self.assertEqual(self.cut_plot.y_range_font_size, 13)
        self.assertEqual(self.cut_plot.x_label_size, 12)
        self.assertEqual(self.cut_plot.y_label_size, 11)

    def test_increment_all_fonts(self):
        fonts_config = {
            "title_size": 15,
            "x_range_font_size": 14,
            "y_range_font_size": 13,
            "x_label_size": 12,
            "y_label_size": 11,
        }
        self.cut_plot.all_fonts_size = fonts_config

        self.cut_plot.increase_all_fonts()
        self.assertEqual(self.cut_plot.title_size, 16)
        self.assertEqual(self.cut_plot.x_range_font_size, 15)
        self.assertEqual(self.cut_plot.y_range_font_size, 14)
        self.assertEqual(self.cut_plot.x_label_size, 13)
        self.assertEqual(self.cut_plot.y_label_size, 12)
