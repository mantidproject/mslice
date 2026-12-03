import unittest
from unittest import mock

import numpy as np
from mantid.simpleapi import (
    AddSampleLog,
    ConvertToMD,
    CreateMDHistoWorkspace,
    CreateSampleWorkspace,
    CreateSimulationWorkspace,
)
from matplotlib.axes import Axes

from mslice.cli._mslice_commands import (
    ConvertToChi,
    ConvertToChiMag,
    ConvertToCrossSection,
    ConvertToGDOS,
    Cut,
    GenerateScript,
    KeepFigure,
    Load,
    MakeCurrent,
    MakeProjection,
    PlotCut,
    PlotSlice,
    Slice,
    SymmetriseSQE,
)
from mslice.cli.plotfunctions import errorbar
from mslice.models.projection.powder.mantid_projection_calculator import (
    MantidProjectionCalculator,
)
from mslice.plotting.plot_window.slice_plot import SlicePlot
from mslice.presenters.cut_plotter_presenter import CutPlotterPresenter
from mslice.presenters.interfaces.main_presenter import MainPresenterInterface
from mslice.presenters.powder_projection_presenter import PowderProjectionPresenter
from mslice.presenters.slice_plotter_presenter import SlicePlotterPresenter
from mslice.views.interfaces.powder_projection_view import PowderView
from mslice.workspace import wrap_workspace
from mslice.workspace.histogram_workspace import HistogramWorkspace
from mslice.workspace.pixel_workspace import PixelWorkspace
from mslice.workspace.workspace import Workspace


class CommandLineTest(unittest.TestCase):
    def create_workspace(self, name):
        workspace = CreateSampleWorkspace(
            OutputWorkspace=name,
            NumBanks=1,
            BankPixelWidth=5,
            XMin=0.1,
            XMax=3.1,
            BinWidth=0.1,
            XUnit="DeltaE",
        )
        AddSampleLog(Workspace=workspace, LogName="Ei", LogText="3.", LogType="Number")
        sim_scattering_data = np.arange(0, 1.5, 0.002).reshape(30, 25).transpose()
        for i in range(workspace.getNumberHistograms()):
            workspace.setY(i, sim_scattering_data[i])
        workspace = wrap_workspace(workspace, name)
        workspace.is_PSD = False
        workspace.limits["MomentumTransfer"] = [0.1, 3.1, 0.1]
        workspace.limits["|Q|"] = [0.1, 3.1, 0.1]
        workspace.limits["DeltaE"] = [-10, 15, 1]
        workspace.e_fixed = 10
        return workspace

    def create_pixel_workspace(self, name):
        sim_workspace = CreateSimulationWorkspace(
            Instrument="MAR",
            BinParams=[-10, 1, 10],
            UnitX="DeltaE",
            OutputWorkspace=name,
        )
        AddSampleLog(sim_workspace, LogName="Ei", LogText="3.", LogType="Number")
        sim_workspace = ConvertToMD(
            InputWorkspace=sim_workspace,
            OutputWorkspace=name,
            QDimensions="|Q|",
            dEAnalysisMode="Direct",
            MinValues="-10,0,0",
            MaxValues="10,6,500",
            SplitInto="50,50",
        )
        workspace = wrap_workspace(sim_workspace, name)
        workspace.is_PSD = True
        workspace.limits["MomentumTransfer"] = [0.1, 3.1, 0.1]
        workspace.limits["|Q|"] = [0.1, 3.1, 0.1]
        workspace.limits["DeltaE"] = [-10, 15, 1]
        workspace.e_fixed = 10
        workspace.ef_defined = True
        return workspace

    def create_histo_workspace(self, name):
        signal = list(range(100))
        error = np.zeros(100) + 2
        workspace = CreateMDHistoWorkspace(
            Dimensionality=2,
            Extents="0,100,0,100",
            SignalInput=signal,
            ErrorInput=error,
            NumberOfBins="10,10",
            Names="Dim1,Dim2",
            Units="U,U",
            OutputWorkspace=name,
        )
        workspace = wrap_workspace(workspace, name)
        workspace.is_PSD = True
        return workspace

    @mock.patch("mslice.cli._mslice_commands.get_workspace_handle")
    @mock.patch("mslice.app.presenters.get_dataloader_presenter")
    @mock.patch("mslice.cli._mslice_commands.ospath.exists")
    def test_load(self, ospath_mock, get_dlp, get_workspace_mock):
        ospath_mock.return_value = True
        path = "made_up_path"
        Load(path)

        get_dlp().load_workspace.assert_called_once_with(
            [path], False, force_overwrite=-1
        )
        get_workspace_mock.assert_called_with(path)

    @mock.patch("mslice.cli._mslice_commands.get_workspace_handle")
    @mock.patch("mslice.app.presenters.get_dataloader_presenter")
    @mock.patch("mslice.cli._mslice_commands.ospath")
    def test_load_merge(self, ospath_mock, get_dlp, get_workspace_mock):
        path = "made_up_path+another_made_up_path"
        ospath_mock.exists.side_effect = [False, True, True]
        ospath_mock.splitext.return_value = [path]
        Load(path)

        get_dlp().load_workspace.assert_called_once_with(
            [path], True, force_overwrite=-1
        )
        get_workspace_mock.assert_called_with(path)

    @mock.patch("mslice.app.presenters.get_powder_presenter")
    def test_projection(self, get_pp):
        get_pp.return_value = PowderProjectionPresenter(
            mock.create_autospec(PowderView), MantidProjectionCalculator()
        )
        get_pp().register_master(mock.create_autospec(MainPresenterInterface))
        workspace = self.create_workspace("test_projection_cli")
        workspace.is_PSD = True
        result = MakeProjection(workspace, "|Q|", "DeltaE")
        signal = result.get_signal()
        self.assertEqual(type(result), PixelWorkspace)
        self.assertAlmostEqual(signal[0][0], 0, 2)
        self.assertAlmostEqual(signal[0][11], 0.175, 2)
        self.assertAlmostEqual(signal[0][28], 0.4248, 2)

    @mock.patch("mslice.scripting.generate_script")
    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_generate_script_works_as_expected(self, gfm, generate_script):
        workspace = self.create_workspace("__test")
        filename = "filename"
        plot_handler = gfm.get_active_figure().plot_handler

        GenerateScript(InputWorkspace=workspace, filename=filename)

        generate_script.assert_called_once_with(
            ws_name=workspace.name[2:], filename=filename, plot_handler=plot_handler
        )

    @mock.patch("mslice.app.presenters.get_powder_presenter")
    def test_projection_fail_non_PSD(self, get_pp):
        get_pp.return_value = PowderProjectionPresenter(
            mock.create_autospec(PowderView), MantidProjectionCalculator()
        )
        workspace = self.create_workspace("test_projection_cli")
        with self.assertRaises(RuntimeError):
            MakeProjection(workspace, "|Q|", "DeltaE")

    @mock.patch("mslice.app.presenters.get_slice_plotter_presenter")
    def test_slice_non_psd(self, get_spp):
        get_spp.return_value = SlicePlotterPresenter()
        workspace = self.create_workspace("test_slice_cli")
        result = Slice(workspace)
        signal = result.get_signal()
        self.assertEqual(type(result), Workspace)
        self.assertAlmostEqual(0.425, signal[1][10], 2)
        self.assertAlmostEqual(0.925, signal[4][11], 2)

    @mock.patch("mslice.app.presenters.get_slice_plotter_presenter")
    def test_slice_non_psd_axes_specified(self, get_spp):
        get_spp.return_value = SlicePlotterPresenter()
        workspace = self.create_workspace("test_slice_cli_axes")
        result = Slice(workspace, "DeltaE,0,15,1", "|Q|,0,3,0.1")
        signal = result.get_signal()
        self.assertEqual(type(result), Workspace)
        self.assertAlmostEqual(0.425, signal[2][0], 2)
        self.assertAlmostEqual(0.925, signal[5][1], 2)

    @mock.patch("mslice.cli._mslice_commands.is_gui")
    @mock.patch("mslice.app.presenters.get_cut_plotter_presenter")
    def test_cut_non_psd(self, get_cpp, is_gui):
        is_gui.return_value = True
        get_cpp.return_value = CutPlotterPresenter()
        workspace = self.create_workspace("test_workspace_cut_cli")
        # test rebin
        rebin_result = Cut(workspace)
        rebin_signal = rebin_result.get_signal()
        self.assertEqual(type(rebin_result), HistogramWorkspace)
        self.assertAlmostEqual(1.129, rebin_signal[5], 2)
        self.assertAlmostEqual(1.375, rebin_signal[8], 2)
        # test integration, keeping partially covered bins
        int_result = Cut(workspace, Algorithm="Integration", ExcludePartialBins=False)
        int_signal = int_result.get_signal()
        self.assertAlmostEqual(2.258, int_signal[5], 2)
        self.assertAlmostEqual(1.375, int_signal[8], 2)
        # By default partially covered bins are excluded. The default integration range
        # (DeltaE -10 to 15 meV) is wider than the data (0.1 to 3.1 meV), so all bins are.
        excluded_signal = Cut(workspace, Algorithm="Integration").get_signal()
        self.assertTrue(np.all(np.isnan(excluded_signal)))

    @mock.patch("mslice.app.presenters.get_slice_plotter_presenter")
    def test_slice_psd(self, get_spp):
        get_spp.return_value = SlicePlotterPresenter()
        workspace = self.create_pixel_workspace("test_slice_psd_cli")
        result = Slice(workspace)
        signal = result.get_signal()
        self.assertEqual(type(result), HistogramWorkspace)
        self.assertEqual(60, signal[0][9])
        self.assertEqual(110, signal[3][7])
        self.assertEqual(105, signal[5][6])

    @mock.patch("mslice.cli._mslice_commands.is_gui")
    @mock.patch("mslice.app.presenters.get_cut_plotter_presenter")
    def test_cut_psd(self, get_cpp, is_gui):
        is_gui.return_value = True
        get_cpp.return_value = CutPlotterPresenter()
        workspace = self.create_pixel_workspace("test_workspace_cut_psd_cli")
        # test rebin
        rebin_result = Cut(workspace)
        rebin_signal = rebin_result.get_signal()
        self.assertEqual(type(rebin_result), HistogramWorkspace)
        self.assertEqual(128, rebin_signal[0])
        self.assertEqual(192, rebin_signal[29])
        self.assertEqual(429, rebin_signal[15])
        # test Integration, keeping partially covered bins
        int_result = Cut(workspace, Algorithm="Integration", ExcludePartialBins=False)
        int_signal = int_result.get_signal()
        self.assertEqual(type(int_result), HistogramWorkspace)
        self.assertAlmostEqual(64, int_signal[0], 2)
        self.assertAlmostEqual(192, int_signal[29], 2)
        self.assertAlmostEqual(1287, int_signal[15], 2)
        # By default partially covered bins are excluded. The default integration range
        # (DeltaE -10 to 15 meV) is wider than the data (-10 to 10 meV), so all bins are.
        excluded_signal = Cut(workspace, Algorithm="Integration").get_signal()
        self.assertTrue(np.all(np.isnan(excluded_signal)))

    @mock.patch("mslice.app.presenters.get_slice_plotter_presenter")
    def test_slice_fail_workspace_type(self, get_spp):
        get_spp.return_value = SlicePlotterPresenter()
        workspace = self.create_histo_workspace("test_slice_fail_type_cli")
        with self.assertRaises(RuntimeError):
            Slice(workspace)

    @mock.patch("mslice.app.presenters.get_cut_plotter_presenter")
    def test_cut_fail_workspace_type(self, get_cpp):
        get_cpp.return_value = CutPlotterPresenter()
        workspace = self.create_histo_workspace("test_cut_fail_type_cli")
        with self.assertRaises(RuntimeError):
            Cut(workspace)

    def test_plot_slice(self):
        slice_ws = Slice(self.create_pixel_workspace("test_plot_slice_cli"))
        with mock.patch("mslice.app.presenters.cli_slice_plotter_presenter") as spp:
            PlotSlice(slice_ws)
        spp.plot_from_cache.assert_called_once_with(slice_ws)

    def test_plot_slice_non_psd(self):
        slice_ws = Slice(self.create_workspace("test_plot_slice_non_psd_cli"))
        with mock.patch("mslice.app.presenters.cli_slice_plotter_presenter") as spp:
            PlotSlice(slice_ws)
        spp.plot_from_cache.assert_called_once_with(slice_ws)

    @mock.patch("mslice.cli._mslice_commands.is_gui")
    @mock.patch("mslice.app.presenters.cli_cut_plotter_presenter")
    def test_plot_cut(self, cpp, is_gui):
        is_gui.return_value = True
        workspace = self.create_pixel_workspace("test_plot_cut_cli")
        cut = Cut(workspace)
        PlotCut(cut)
        cpp.plot_cut_from_workspace.assert_called_once_with(
            cut, intensity_range=(None, None), plot_over=False
        )

    @mock.patch("mslice.cli._mslice_commands.is_gui")
    @mock.patch("mslice.app.presenters.cli_cut_plotter_presenter")
    def test_plot_cut_non_psd(self, cpp, is_gui):
        is_gui.return_value = True
        workspace = self.create_workspace("test_plot_cut_non_psd_cli")
        cut = Cut(workspace)
        PlotCut(cut)
        cpp.plot_cut_from_workspace.assert_called_once_with(
            cut, intensity_range=(None, None), plot_over=False
        )

    @mock.patch("mantid.plots.axesfunctions.errorbar")
    @mock.patch("mslice.cli._mslice_commands.is_gui")
    def test_errorbar_command(self, is_gui, mantid_errorbar):
        is_gui.return_value = True
        workspace = self.create_workspace("test_plot_cut_non_psd_cli")
        cut = Cut(workspace)
        ax = mock.Mock(spec=Axes)
        ax.get_ylim.return_value = (0.0, 1.0)
        ax.lines = mock.Mock

        errorbar(ax, cut, plot_over=False)
        ax.autoscale.assert_called_once_with()
        mantid_errorbar.assert_called_once_with(ax, cut.raw_ws, label=cut.name)

        with mock.patch("mslice.app.presenters.get_cut_plotter_presenter") as get_cpp:
            get_cpp().get_cache().__getitem__().cut_axis.units = "|Q|"
            errorbar(ax, cut, plot_over=True)
            get_cpp().get_cache.assert_called()

    @mock.patch("mantid.plots.axesfunctions.errorbar")
    @mock.patch("mslice.cli._mslice_commands.is_gui")
    def test_errorbar_command_with_intensity(self, is_gui, mantid_errorbar):
        is_gui.return_value = True
        workspace = self.create_workspace("test_plot_cut_non_psd_cli")
        cut = Cut(workspace)
        ax = mock.Mock(spec=Axes)
        ax.get_ylim.return_value = (0.0, 1.0)
        ax.lines = mock.Mock

        errorbar(ax, cut, plot_over=False, intensity_range=("1.1", "1.5"))
        ax.autoscale.assert_called_once_with()
        ax.set_ylim.assert_called_once_with("1.1", "1.5")
        mantid_errorbar.assert_called_once_with(ax, cut.raw_ws, label=cut.name)

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_keep_figure_works_for_last_figure_number(self, gfm):
        KeepFigure()
        gfm.set_figure_as_kept.assert_called_with(None)

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_keep_figure_works_on_figure_number(self, gfm):
        KeepFigure(1)
        gfm.set_figure_as_kept.assert_called_with(1)

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_make_current_works_on_last_figure_number(self, gfm):
        gfm.set_figure_as_current = mock.Mock()

        MakeCurrent()

        gfm.set_figure_as_current.assert_called_with(None)

    @mock.patch("mslice.cli._mslice_commands.is_gui")
    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    @mock.patch("mslice.app.presenters.cli_cut_plotter_presenter")
    def test_that_make_current_works_on_figure_number(self, cpp, gfm, is_gui):
        is_gui.return_value = True
        gfm.set_figure_as_current = mock.Mock()
        workspace = self.create_workspace("test_make_current")
        cut_ws = Cut(workspace)
        figure_number = PlotCut(cut_ws)

        MakeCurrent(figure_number)

        gfm.set_figure_as_current.assert_called_with(figure_number)

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_convert_to_chi_is_called_correctly(self, gfm):
        figure_mock = mock.MagicMock()
        plot_handler_mock = mock.MagicMock(spec=SlicePlot)
        plot_handler_mock.plot_window = mock.MagicMock()
        figure_mock.plot_handler = plot_handler_mock
        gfm.get_figure_by_number = mock.Mock(return_value=figure_mock)

        ConvertToChi(1)

        plot_handler_mock.plot_window.action_chi_qe.trigger.assert_called_once_with()

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_convert_to_chi_mag_is_called_correctly(self, gfm):
        figure_mock = mock.MagicMock()
        plot_handler_mock = mock.MagicMock(spec=SlicePlot)
        plot_handler_mock.plot_window = mock.MagicMock()
        figure_mock.plot_handler = plot_handler_mock
        gfm.get_figure_by_number = mock.Mock(return_value=figure_mock)

        ConvertToChiMag(1)

        plot_handler_mock.plot_window.action_chi_qe_magnetic.trigger.assert_called_once_with()

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_convert_to_cross_section_is_called_correctly(self, gfm):
        figure_mock = mock.MagicMock()
        plot_handler_mock = mock.MagicMock(spec=SlicePlot)
        plot_handler_mock.plot_window = mock.MagicMock()
        figure_mock.plot_handler = plot_handler_mock
        gfm.get_figure_by_number = mock.Mock(return_value=figure_mock)

        ConvertToCrossSection(1)

        plot_handler_mock.plot_window.action_d2sig_dw_de.trigger.assert_called_once_with()

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_convert_to_symmetrise_sqe_is_called_correctly(self, gfm):
        figure_mock = mock.MagicMock()
        plot_handler_mock = mock.MagicMock(spec=SlicePlot)
        plot_handler_mock.plot_window = mock.MagicMock()
        figure_mock.plot_handler = plot_handler_mock
        gfm.get_figure_by_number = mock.Mock(return_value=figure_mock)

        SymmetriseSQE(1)

        plot_handler_mock.plot_window.action_symmetrised_sqe.trigger.assert_called_once_with()

    @mock.patch("mslice.cli._mslice_commands.GlobalFigureManager")
    def test_that_convert_to_gdos_is_called_correctly(self, gfm):
        figure_mock = mock.MagicMock()
        plot_handler_mock = mock.MagicMock(spec=SlicePlot)
        plot_handler_mock.plot_window = mock.MagicMock()
        figure_mock.plot_handler = plot_handler_mock
        gfm.get_figure_by_number = mock.Mock(return_value=figure_mock)

        ConvertToGDOS(1)

        plot_handler_mock.plot_window.action_gdos.trigger.assert_called_once_with()
