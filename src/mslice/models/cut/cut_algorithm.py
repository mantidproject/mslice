import numpy as np
from mantid.api import PythonAlgorithm, WorkspaceProperty
from mantid.kernel import (
    Direction,
    PropertyManagerProperty,
    StringListValidator,
    StringMandatoryValidator,
)
from mantid.simpleapi import (
    AddSampleLog,
    BinMD,
    ConvertSpectrumAxis,
    ConvertToMD,
    CopyLogs,
    CreateMDHistoWorkspace,
    CreateSimulationWorkspace,
    DeleteWorkspace,
    IntegrateMDHistoWorkspace,
    Integration,
    Rebin2D,
    SofQW3,
    TransformMD,
    Transpose,
)

from mslice.models.alg_workspace_ops import fill_in_missing_input, get_number_of_steps
from mslice.models.axis import Axis
from mslice.models.labels import is_momentum, is_twotheta
from mslice.models.units import EnergyUnits
from mslice.workspace.helperfunctions import attribute_to_log

from .cut_normalisation import normalize_workspace

# The Integration algorithm bins the integration axis into this many sub-bins to find out
# which parts of the integration range actually contain data.
_N_FINE_BINS = 100
# Fraction of the integration range that may lack data before a cut bin counts as only
# partially covered. Non-zero only to absorb floating-point rounding of the fine binning.
_COVERAGE_TOLERANCE = 1e-3


class Cut(PythonAlgorithm):
    def PyInit(self):
        self.declareProperty(
            WorkspaceProperty("InputWorkspace", "", direction=Direction.Input)
        )
        self.declareProperty(
            PropertyManagerProperty("CutAxis", {}, direction=Direction.Input),
            doc="MSlice Axis object as a dictionary",
        )
        self.declareProperty(
            PropertyManagerProperty("IntegrationAxis", {}, direction=Direction.Input),
            doc="MSlice Axis object as a dictionary",
        )
        self.declareProperty("EMode", "Direct", StringMandatoryValidator())
        self.declareProperty("PSD", False)
        self.declareProperty("NormToOne", False)
        self.declareProperty(
            "Algorithm", "Rebin", StringListValidator(["Rebin", "Integration"])
        )
        self.declareProperty(
            "ExcludePartialBins",
            True,
            doc="Only used by the Integration algorithm. If True, cut bins whose integration "
            "range is not fully covered by data (detector gaps, kinematic limits) are set to "
            "NaN instead of being underestimated.",
        )
        self.declareProperty(
            WorkspaceProperty("OutputWorkspace", "", direction=Direction.Output)
        )

    def PyExec(self):
        workspace = self.getProperty("InputWorkspace").value
        cut_dict = self.getProperty("CutAxis").value
        cut_axis = Axis(
            cut_dict["units"].value,
            cut_dict["start"].value,
            cut_dict["end"].value,
            cut_dict["step"].value,
            cut_dict["e_unit"].value,
        )
        int_dict = self.getProperty("IntegrationAxis").value
        int_axis = Axis(
            int_dict["units"].value,
            int_dict["start"].value,
            int_dict["end"].value,
            int_dict["step"].value,
            int_dict["e_unit"].value,
        )
        e_mode = self.getProperty("EMode").value
        PSD = self.getProperty("PSD").value
        norm_to_one = self.getProperty("NormToOne").value
        algo = self.getProperty("Algorithm").value
        exclude_partial_bins = self.getProperty("ExcludePartialBins").value
        cut = compute_cut(
            workspace,
            cut_axis,
            int_axis,
            e_mode,
            PSD,
            norm_to_one,
            algo,
            exclude_partial_bins,
        )
        if "DeltaE" in cut_axis.units and cut_axis.scale != 1.0:
            cut = TransformMD(
                InputWorkspace=cut,
                Scaling=[EnergyUnits(cut_axis.e_unit).factor_from_meV()],
            )
        attribute_to_log(
            {
                "axes": [cut_axis, int_axis],
                "norm_to_one": norm_to_one,
                "algorithm": algo,
            },
            cut,
        )
        self.setProperty("OutputWorkspace", cut)

    def category(self):
        return "MSlice"


def compute_cut(
    selected_workspace,
    cut_axis,
    integration_axis,
    e_mode,
    PSD,
    is_norm,
    algo,
    exclude_partial_bins=True,
):
    # Only the Integration algorithm underestimates partially covered bins (see #835);
    # Rebin averages over the available data instead.
    exclude_partial_bins = exclude_partial_bins and "Integration" in algo
    if PSD:
        cut = _compute_cut_PSD(
            selected_workspace, cut_axis, integration_axis, algo, exclude_partial_bins
        )
    else:
        cut = _compute_cut_nonPSD(
            selected_workspace,
            cut_axis,
            integration_axis,
            e_mode,
            algo,
            exclude_partial_bins,
        )
    if is_norm:
        normalize_workspace(cut)
    return cut


def _compute_cut_PSD(
    selected_workspace, cut_axis, integration_axis, algo, exclude_partial_bins=False
):
    cut_axis.units = cut_axis.units.replace("2Theta", "Degrees")
    integration_axis.units = integration_axis.units.replace("2Theta", "Degrees")
    fill_in_missing_input(cut_axis, selected_workspace)
    n_steps = get_number_of_steps(cut_axis)
    cut_binning = " ,".join(
        map(str, (cut_axis.units, cut_axis.start_meV, cut_axis.end_meV, n_steps))
    )
    integration_binning = (
        integration_axis.units
        + ","
        + str(integration_axis.start_meV)
        + ","
        + str(integration_axis.end_meV)
        + (",1" if "Rebin" in algo else f",{_N_FINE_BINS}")
    )

    ws = BinMD(
        InputWorkspace=selected_workspace,
        AxisAligned="1",
        AlignedDim0=integration_binning,
        AlignedDim1=cut_binning,
        StoreInADS=False,
    )
    if "Integration" in algo:
        x0, x1 = (integration_axis.start_meV, integration_axis.end_meV)
        # Fraction of the _N_FINE_BINS integration sub-bins that contain events, per cut bin
        coverage = np.sum(ws.getNumEventsArray() != 0.0, axis=0) / _N_FINE_BINS
        norm_fac = coverage * (x1 - x0)
        ws = IntegrateMDHistoWorkspace(ws, P1Bin=[x0, x1], P2Bin=[], StoreInADS=False)
        ws.setSignalArray(ws.getSignalArray() * norm_fac)
        ws.setErrorSquaredArray(ws.getErrorSquaredArray() * np.square(norm_fac))
        if exclude_partial_bins:
            partial = _is_partially_covered(coverage)
            ws.setSignalArray(np.where(partial, np.nan, ws.getSignalArray()))
            ws.setErrorSquaredArray(
                np.where(partial, np.nan, ws.getErrorSquaredArray())
            )
    return ws


def _compute_cut_nonPSD(
    selected_workspace,
    cut_axis,
    integration_axis,
    emode,
    algo,
    exclude_partial_bins=False,
):
    cut_binning = " ,".join(
        map(str, (cut_axis.start_meV, cut_axis.step_meV, cut_axis.end_meV))
    )
    int_binning = " ,".join(
        map(
            str,
            (
                integration_axis.start_meV,
                integration_axis.end_meV - integration_axis.start_meV,
                integration_axis.end_meV,
            ),
        )
    )
    idx = 0 if "Rebin" in algo else 1
    unit = "DeltaE"
    name = "__MSL_EnergyTransfer"
    if is_momentum(cut_axis.units):
        ws_out = _cut_nonPSD_momentum(
            cut_binning,
            int_binning,
            emode,
            selected_workspace,
            algo,
            exclude_partial_bins,
        )
        idx = 1
        unit = "MomentumTransfer"
        name = "__MSL_|Q|"
    elif is_twotheta(cut_axis.units):
        ws_out = _cut_nonPSD_theta(
            int_binning, cut_binning, selected_workspace, algo, exclude_partial_bins
        )
        # Both algorithms now return one spectrum per 2Theta cut bin
        idx = 1
        unit = "Degrees"
        name = "__MSL_Theta"
    elif integration_axis.units == "|Q|":
        ws_out = _cut_nonPSD_momentum(
            int_binning,
            cut_binning,
            emode,
            selected_workspace,
            algo,
            exclude_partial_bins,
        )
    else:
        ws_out = _cut_nonPSD_theta(
            cut_binning, int_binning, selected_workspace, algo, exclude_partial_bins
        )
    xdim = ws_out.getDimension(idx)
    extents = " ,".join(map(str, (xdim.getMinimum(), xdim.getMaximum())))

    # Hack to (deep) copy log data (ExperimentInfo)
    _tmpws = CreateSimulationWorkspace(
        Instrument="MAR",
        BinParams=[-1, 1, 1],
        UnitX="DeltaE",
        OutputWorkspace=name,
        EnableLogging=False,
    )
    CopyLogs(ws_out, _tmpws, EnableLogging=False)
    AddSampleLog(
        _tmpws, LogName="Ei", LogText="3.", LogType="Number", EnableLogging=False
    )
    _tmpws = ConvertToMD(
        _tmpws,
        EnableLogging=False,
        StoreInADS=False,
        PreprocDetectorsWS="-",
        QDimensions="|Q|",
        dEAnalysisMode="Direct",
    )
    # TODO: Refactor the above code after Mantid framework has been changed to avoid the hack.
    # The above lines create an empty MD workspace with the same logs as the calculated Workspace2D output of the
    # cut algorithms. These logs are then copied (using copyExperimentInfos below) to the generated MDHistoWorkspace
    # Ideally we should be able to use the CopyLogs algorithm between a Workspace2D and MD workspace or
    # copyExperimentInfos should understand a Workspace2D input, either of which will need changes to Mantid.
    ws_out = CreateMDHistoWorkspace(
        SignalInput=ws_out.extractY(),
        ErrorInput=ws_out.extractE(),
        Dimensionality=1,
        Extents=extents,
        NumberOfBins=xdim.getNBins(),
        Names=name,
        Units=unit,
        StoreInADS=False,
        EnableLogging=False,
    )
    ws_out.copyExperimentInfos(_tmpws)
    DeleteWorkspace(_tmpws, EnableLogging=False)

    return ws_out


def _cut_nonPSD_general(
    ax1_binning, ax2_binning, selected_workspace, algo, exclude_partial_bins=False
):
    """Cut a (DeltaE, 2Theta) workspace. ax1 is the energy binning, ax2 the 2Theta binning.
    One of the two is a single bin, which is the integration axis."""
    if "Integration" in algo:
        ax1 = [float(x1) for x1 in ax1_binning.split(",")]
        ax2 = [float(x2) for x2 in ax2_binning.split(",")]
        integrate_over_energy = _is_single_bin(ax1)
        if integrate_over_energy:
            ax1_binning = _fine_binning(ax1)
        else:
            ax2_binning = _fine_binning(ax2)
        # Fractional-area rebinning onto a fine grid along the integration axis records
        # which parts of the integration range have data, as the |Q| path does with SofQW3.
        ws_fine = Rebin2D(
            InputWorkspace=selected_workspace,
            Axis1Binning=ax1_binning,
            Axis2Binning=ax2_binning,
            StoreInADS=False,
            UseFractionalArea=True,
            EnableLogging=False,
        )
        if integrate_over_energy:
            ws_out = _integrate_fine_workspace(
                ws_fine, ax1[0], ax1[2], False, exclude_partial_bins
            )
        else:
            ws_out = _integrate_fine_workspace(
                ws_fine, ax2[0], ax2[2], True, exclude_partial_bins
            )
    else:
        ws_out = Rebin2D(
            InputWorkspace=selected_workspace,
            Axis1Binning=ax1_binning,
            Axis2Binning=ax2_binning,
            StoreInADS=False,
            UseFractionalArea=True,
            EnableLogging=False,
        )
    return ws_out


def _cut_nonPSD_theta(
    ax1_binning, ax2_binning, selected_workspace, algo, exclude_partial_bins=False
):
    converted_nonpsd = ConvertSpectrumAxis(
        InputWorkspace=selected_workspace, Target="theta", StoreInADS=False
    )
    ws_out = _cut_nonPSD_general(
        ax1_binning, ax2_binning, converted_nonpsd, algo, exclude_partial_bins
    )
    return ws_out


def _cut_indirect_or_direct(q_binning, e_binning, emode, selected_workspace):
    if "Indirect" in emode and selected_workspace.run().hasProperty("Efix"):
        ws_out = SofQW3(
            InputWorkspace=selected_workspace,
            QAxisBinning=q_binning,
            EAxisBinning=e_binning,
            EMode=emode,
            StoreInADS=False,
            EFixed=selected_workspace.run().getProperty("Efix").value,
            EnableLogging=False,
        )
    else:
        ws_out = SofQW3(
            InputWorkspace=selected_workspace,
            OutputWorkspace="out",
            EMode=emode,
            QAxisBinning=q_binning,
            EAxisBinning=e_binning,
            StoreInADS=False,
            EnableLogging=False,
        )
    return ws_out


def _cut_nonPSD_momentum(
    q_binning, e_binning, emode, selected_workspace, algo, exclude_partial_bins=False
):
    if "Integration" in algo:
        qbins = [float(q) for q in q_binning.split(",")]
        ebins = [float(e) for e in e_binning.split(",")]
        if _is_single_bin(qbins):
            ws_fine = _cut_indirect_or_direct(
                _fine_binning(qbins), e_binning, emode, selected_workspace
            )
            ws_out = _integrate_fine_workspace(
                ws_fine, qbins[0], qbins[2], True, exclude_partial_bins
            )
        else:
            ws_fine = _cut_indirect_or_direct(
                q_binning, _fine_binning(ebins), emode, selected_workspace
            )
            ws_out = _integrate_fine_workspace(
                ws_fine, ebins[0], ebins[2], False, exclude_partial_bins
            )
    else:
        ws_out = _cut_indirect_or_direct(
            q_binning, e_binning, emode, selected_workspace
        )
    return ws_out


def _is_single_bin(bins):
    """True if Rebin parameters [start, step, end] describe a single bin."""
    return np.abs((bins[2] - bins[0]) - bins[1]) < 0.0001


def _fine_binning(bins):
    """Rebin parameters splitting the range of [start, step, end] into _N_FINE_BINS bins."""
    return ",".join(map(str, [bins[0], (bins[2] - bins[0]) / _N_FINE_BINS, bins[2]]))


def _integrate_fine_workspace(
    ws_fine, lower, upper, integrate_over_spectra, exclude_partial_bins
):
    """Integrate a workspace that is finely binned along the integration axis.

    :param ws_fine: output of SofQW3 or Rebin2D. The integration axis is the spectrum
                    (vertical) axis if integrate_over_spectra, otherwise the X axis.
    :return: Workspace2D with one spectrum per cut bin and a single bin. Cut bins whose
             integration range is only partially covered by data are NaN if
             exclude_partial_bins is set.
    """
    coverage = _fine_bin_coverage(ws_fine, integrate_over_spectra)
    ws_out = ws_fine
    if integrate_over_spectra:
        ws_out = Transpose(InputWorkspace=ws_out, EnableLogging=False)
    ws_out = Integration(
        InputWorkspace=ws_out,
        RangeLower=lower,
        RangeUpper=upper,
        EnableLogging=False,
    )
    if exclude_partial_bins:
        nan_values = np.full(ws_out.blocksize(), np.nan)
        for i in np.flatnonzero(_is_partially_covered(coverage)):
            ws_out.setY(int(i), nan_values)
            ws_out.setE(int(i), nan_values)
    return ws_out


def _fine_bin_coverage(ws_fine, integrate_over_spectra):
    """Fraction of the integration range that contains data, for each cut bin.

    A fine bin counts as having data if any detector pixel overlaps it, which a
    RebinnedOutput workspace (from SofQW3 or Rebin2D with UseFractionalArea) records as a
    non-zero fractional area. Sub-bins are weighted by their width.
    """
    n_hist = ws_fine.getNumberHistograms()
    if hasattr(ws_fine, "readF"):
        has_data = np.array([ws_fine.readF(i) for i in range(n_hist)]) > 0
    else:
        # Not expected: without fractional areas, fall back to "has non-zero signal",
        # which also treats genuinely empty (zero-count) regions as missing.
        signal = ws_fine.extractY()
        has_data = np.isfinite(signal) & (signal != 0)
    if integrate_over_spectra:
        edges = np.asarray(ws_fine.getAxis(1).extractValues(), dtype=float)
        widths = np.diff(edges) if len(edges) == n_hist + 1 else np.ones(n_hist)
        return widths @ has_data / np.sum(widths)
    widths = np.diff(np.asarray(ws_fine.readX(0), dtype=float))
    return has_data @ widths / np.sum(widths)


def _is_partially_covered(coverage):
    return np.asarray(coverage) < 1.0 - _COVERAGE_TOLERANCE
