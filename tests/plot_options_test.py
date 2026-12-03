import sys
import unittest
from unittest.mock import Mock

from qtpy.QtWidgets import QApplication

from mslice.plotting.plot_window.plot_options import CutPlotOptions

LINE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # blue, orange, green


def _line_options(label, color):
    return {
        "label": label,
        "color": color,
        "style": "-",
        "width": "1.5",
        "marker": "o",
        "error_bar": True,
        "shown": True,
        "legend": True,
    }


class CutPlotOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication(sys.argv)

    def setUp(self):
        self.dialog = CutPlotOptions(None, redraw_signal=Mock())

    def tearDown(self):
        self.dialog.deleteLater()

    def _set_lines(self, number_of_lines):
        self.dialog.set_line_options(
            [_line_options(f"line{i}", LINE_COLORS[i]) for i in range(number_of_lines)]
        )

    @staticmethod
    def _select(combo_box, text):
        index = combo_box.findText(text)
        combo_box.setCurrentIndex(index)
        combo_box.activated.emit(index)

    def _options(self, key):
        return [opts[key] for opts in self.dialog.get_line_options()]

    def test_all_lines_options_hidden_for_single_line(self):
        self._set_lines(1)
        self.assertTrue(self.dialog.all_lines_options.isHidden())

    def test_all_lines_options_shown_for_several_lines(self):
        self._set_lines(2)
        self.assertFalse(self.dialog.all_lines_options.isHidden())

    def test_all_lines_options_hidden_after_removing_lines(self):
        self._set_lines(2)
        self.dialog.remove_line_widget(self.dialog._line_widgets[0])
        self.assertTrue(self.dialog.all_lines_options.isHidden())

    def test_style_applied_to_all_lines(self):
        self._set_lines(3)
        self._select(self.dialog.all_lines_options.line_style, "Dashed")
        self.assertEqual(self._options("style"), ["--", "--", "--"])

    def test_width_applied_to_all_lines(self):
        self._set_lines(3)
        self._select(self.dialog.all_lines_options.line_width, "3.0")
        self.assertEqual(self._options("width"), [3.0, 3.0, 3.0])

    def test_marker_applied_to_all_lines(self):
        self._set_lines(3)
        self._select(self.dialog.all_lines_options.line_marker, "Square")
        self.assertEqual(self._options("marker"), ["s", "s", "s"])

    def test_no_change_entry_leaves_lines_unchanged(self):
        self._set_lines(2)
        line_widget = self.dialog._line_widgets[1]
        line_widget.set_combo_index_from_text(line_widget.line_style, "Dotted")
        self._select(
            self.dialog.all_lines_options.line_style,
            self.dialog.all_lines_options.NO_CHANGE,
        )
        self.assertEqual(self._options("style"), ["-", ":"])

    def test_reselecting_same_style_reapplies_it(self):
        self._set_lines(2)
        self._select(self.dialog.all_lines_options.line_style, "Dashed")
        line_widget = self.dialog._line_widgets[0]
        line_widget.set_combo_index_from_text(line_widget.line_style, "Solid")
        self._select(self.dialog.all_lines_options.line_style, "Dashed")
        self.assertEqual(self._options("style"), ["--", "--"])

    def test_set_combo_index_from_text_ignores_unknown_text(self):
        self._set_lines(1)
        line_widget = self.dialog._line_widgets[0]
        line_widget.set_combo_index_from_text(line_widget.line_style, "Wavy")
        self.assertEqual(self._options("style"), ["-"])

    def test_line_options_column_fits_line_widgets(self):
        self._set_lines(2)
        contents_width = self.dialog.scrollAreaWidgetContents.sizeHint().width()
        self.assertGreaterEqual(self.dialog.scrollArea.minimumWidth(), contents_width)

    def test_other_line_options_untouched(self):
        self._set_lines(2)
        self._select(self.dialog.all_lines_options.line_style, "Dashdot")
        self.assertEqual(self._options("color"), ["blue", "orange"])
        self.assertEqual(self._options("label"), ["line0", "line1"])
        self.assertEqual(self._options("marker"), ["o", "o"])


if __name__ == "__main__":
    unittest.main()
