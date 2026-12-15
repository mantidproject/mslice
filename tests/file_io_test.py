import unittest
from os.path import join
from tempfile import gettempdir
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from mantid.api import MDNormalization
from mantid.kernel import ConfigService
from mantid.simpleapi import CreateMDHistoWorkspace

from mslice.models.axis import Axis
from mslice.models.cut.cut_functions import output_workspace_name
from mslice.models.workspacemanager.file_io import (
    _save_cut_to_ascii,
    _save_slice_to_ascii,
    _to_absolute_path,
    _validate_nxspe_save,
    get_save_directory,
)
from mslice.workspace.histogram_workspace import HistogramWorkspace


class FileIOTest(unittest.TestCase):
    def setUp(self):
        self.mock_dialog = MagicMock()
        self.tempdir = gettempdir()
        self.path = join(self.tempdir, "some_file")
        self.mock_dialog.selectedFiles.return_value = [self.path]

    @patch("mslice.models.workspacemanager.file_io.QFileDialog")
    def test_save_directory_default(self, file_dialog_mock):
        file_dialog_mock.return_value = self.mock_dialog
        self.mock_dialog.selectedNameFilter.return_value = "Nexus (*.nxs)"

        directory, file_name, extension = get_save_directory(default_ext=".nxs")
        self.mock_dialog.setNameFilters.assert_called_once_with(
            ["Nexus (*.nxs)", "NXSPE (*.nxspe)", "Ascii (*.txt)", "Matlab (*.mat)"]
        )
        self.mock_dialog.selectNameFilter.assert_called_once_with("Nexus (*.nxs)")
        self.mock_dialog.exec.assert_called_once()
        self.assertEqual(directory, self.tempdir)
        self.assertEqual(file_name, "some_file.nxs")
        self.assertEqual(extension, ".nxs")

    @patch("mslice.models.workspacemanager.file_io.QFileDialog")
    def test_save_directory_image(self, file_dialog_mock):
        file_dialog_mock.return_value = self.mock_dialog
        self.mock_dialog.selectedNameFilter.return_value = "Image (*.png)"

        directory, file_name, extension = get_save_directory(save_as_image=True)
        self.mock_dialog.setNameFilters.assert_called_once_with(
            [
                "Image (*.png)",
                "PDF (*.pdf)",
                "Nexus (*.nxs)",
                "NXSPE (*.nxspe)",
                "Ascii (*.txt)",
                "Matlab (*.mat)",
            ]
        )
        self.mock_dialog.exec.assert_called_once()
        self.assertEqual(directory, self.tempdir)
        self.assertEqual(file_name, "some_file.png")
        self.assertEqual(extension, ".png")

    @patch("mslice.models.workspacemanager.file_io.QFileDialog")
    def test_save_directory_multiple(self, file_dialog_mock):
        file_dialog_mock.return_value = self.mock_dialog
        file_dialog_mock.getExistingDirectory = Mock(return_value=self.path)

        directory, file_name, extension = get_save_directory(
            multiple_files=True, default_ext=".nxs"
        )
        file_dialog_mock.getExistingDirectory.assert_called_once()
        self.mock_dialog.exec.assert_not_called()
        self.assertEqual(directory, self.path)
        self.assertEqual(file_name, None)
        self.assertEqual(extension, ".nxs")

    @patch("mslice.models.workspacemanager.file_io.QFileDialog")
    def test_save_directory_double_extension(self, file_dialog_mock):
        file_dialog_mock.return_value = self.mock_dialog
        self.path = join(self.tempdir, "some_file.nxs")
        self.mock_dialog.selectedFiles.return_value = [self.path]

        directory, file_name, extension = get_save_directory()
        self.mock_dialog.exec.assert_called_once()
        self.assertEqual(directory, self.tempdir)
        self.assertEqual(file_name, "some_file.nxs")
        self.assertEqual(extension, ".nxs")

    @patch("mslice.models.workspacemanager.file_io.QFileDialog")
    def test_save_directory_cancelled(self, file_dialog_mock):
        file_dialog_mock.return_value = self.mock_dialog
        self.mock_dialog.exec.return_value = False

        result = get_save_directory()
        self.mock_dialog.exec.assert_called_once()
        self.mock_dialog.selectedFiles.assert_not_called()
        self.mock_dialog.selectedNameFilter.assert_not_called()
        self.assertEqual(result, (None, None, None))

    @patch("mslice.models.workspacemanager.file_io._output_data_to_ascii")
    def test_save_cut_to_ascii(self, output_method):
        ws_name = output_workspace_name("workspace", -1.5, 2)
        raw_ws = CreateMDHistoWorkspace(
            SignalInput=[1, 2],
            ErrorInput=[4, 5],
            Dimensionality=1,
            Extents=[-1, 5],
            NumberOfBins=2,
            Names="Dim1",
            Units="units",
            OutputWorkspace=ws_name,
        )
        ws = HistogramWorkspace(raw_ws, ws_name)
        ws.axes = [Axis("DeltaE", 0, 1, 0.1), Axis("Q", 0, 2, 0.2)]
        _save_cut_to_ascii(ws, "some_path")
        output_method.assert_called_once()
        self.assertEqual(output_method.call_args[0][0], "some_path")
        np.testing.assert_array_equal(
            output_method.call_args[0][1], [[-1, 1, 4], [5, 2, 5]]
        )

    @patch("mslice.models.workspacemanager.file_io._output_data_to_ascii")
    def test_save_cut_to_ascii_with_num_events_normalization(self, output_method):
        # Cut from PSD data: 2D MDHisto with a single bin along the first dimension,
        # so the signal and num events arrays have shape (1, n)
        dim0, dim1 = MagicMock(), MagicMock()
        dim0.getNBins.return_value = 1
        dim1.getNBins.return_value = 3
        dim1.getMinimum.return_value = 0.0
        dim1.getMaximum.return_value = 2.0
        raw_ws = MagicMock()
        raw_ws.getDimension.side_effect = [dim0, dim1]
        raw_ws.getSignalArray.return_value = np.array([[2.0, 4.0, 6.0]])
        raw_ws.getErrorSquaredArray.return_value = np.array([[4.0, 16.0, 36.0]])
        raw_ws.getNumEventsArray.return_value = np.array([[2.0, 2.0, 2.0]])
        raw_ws.displayNormalization.return_value = (
            MDNormalization.NumEventsNormalization
        )
        ws = MagicMock()
        ws.raw_ws = raw_ws
        ws.parent = "workspace"
        ws.axes = [Axis("DeltaE", 0, 2, 1), Axis("|Q|", 0, 1, 1)]

        _save_cut_to_ascii(ws, "some_path")

        output_method.assert_called_once()
        np.testing.assert_array_equal(
            output_method.call_args[0][1], [[0, 1, 1], [1, 2, 2], [2, 3, 3]]
        )

    @patch("mslice.models.workspacemanager.file_io._output_data_to_ascii")
    def test_save_slice_to_ascii(self, output_method):
        raw_ws = CreateMDHistoWorkspace(
            SignalInput=[1, 2, 3, 4],
            ErrorInput=[3, 4, 5, 6],
            Dimensionality=2,
            Extents=[-10, 10, -10, 10],
            NumberOfBins="2,2",
            Names="Dim1,Dim2",
            Units="units1,units2",
            OutputWorkspace="workspace",
        )
        ws = HistogramWorkspace(raw_ws, "workspace")
        ws.axes = [Axis("DeltaE", 0, 1, 0.1), Axis("Q", 0, 2, 0.2)]
        _save_slice_to_ascii(ws, "path1")
        output_method.assert_called_once()
        self.assertEqual(output_method.call_args[0][0], "path1")
        np.testing.assert_array_equal(
            output_method.call_args[0][1],
            [[-10, -10, 1, 3], [-10, 10, 3, 5], [10, -10, 2, 4], [10, 10, 4, 6]],
        )

    def test_to_absolute_path_returns_the_same_path_if_it_is_already_absolute(self):
        abs_path = "/c/user/documents/filename.txt"
        self.assertEqual(abs_path, _to_absolute_path(abs_path))

    def test_to_absolute_path_returns_a_path_in_the_default_save_dir_if_the_path_provided_is_relative(
        self,
    ):
        default_save_directory = "/d/user/documents/default_save_dir"
        ConfigService.setString("defaultsave.directory", default_save_directory)

        rel_path = "datadir/filename.txt"
        self.assertEqual(
            join(default_save_directory, rel_path), _to_absolute_path(rel_path)
        )

    @patch("mslice.models.workspacemanager.file_io.QuickError")
    def test_validate_nxspe_save(self, mock_quick_error):
        cases = [
            (0, 1, 0.2, 1, 0, 2, 0, 2),
            (0, 1, 0, 0.8, 0, 2, 0, 2),
            (0, 1, 0, 1, 0, 2, 0.3, 2),
            (0, 1, 0, 1, 0, 2, 0, 1.5),
            (0, 1, 0.2, 0.8, 0, 2, 0, 2),
            (0, 1, 0, 1, 0, 2, 0.3, 1.5),
            (0, 1, 0.2, 0.8, 0, 2, 0.3, 1.5),
            (0, 1, 0.00011, 1, 0, 2, 0, 2),
        ]

        for (
            limit_Q_start,
            limit_Q_end,
            axes_Q_start,
            axes_Q_end,
            limit_deltaE_start,
            limit_deltaE_end,
            axes_deltaE_start,
            axes_deltaE_end,
        ) in cases:
            with self.subTest():
                ws = MagicMock()
                ws.axes = [
                    Axis("Q", axes_Q_start, axes_Q_end, 0.2),
                    Axis("DeltaE", axes_deltaE_start, axes_deltaE_end, 0.1),
                ]
                ws.limits = {
                    "|Q|": [limit_Q_start, limit_Q_end],
                    "DeltaE": [limit_deltaE_start, limit_deltaE_end],
                }
                _validate_nxspe_save(ws)
        self.assertEqual(mock_quick_error.call_count, 8)
