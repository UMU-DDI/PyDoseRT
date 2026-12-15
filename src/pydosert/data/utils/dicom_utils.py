"""DICOM readers for PyDoseRT, backed by pyconvert.

pyconvert's handlers (CT, Dose, Plan, StructureSet) do the parsing; this module turns what they
hold into the SimpleITK images and ``Beam`` lists the rest of PyDoseRT works with. The
``*_to_sitk`` / ``plan_to_beams`` helpers accept handlers from either a DICOM or a NIfTI source.
"""

import math
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
import torch
from pyconvert.handlers.data_reader import DataReader
from pyconvert.handlers.dose import Dose
from pyconvert.handlers.image import CT
from pyconvert.handlers.plan.plan_handler import Plan
from pyconvert.rt_utils.rtstruct_builder import RTSTRUCTBuilder

from pydosert.data.beam import Beam

ROI_SYNONYM_CONFIG = {
      "CTV": [
        "CTV", "CTV_Prostata", "CTV_Prostata_6000", "CTV_Prostata_gol_6000",
        "CTV_Samenblasen_gol_6000", "CTV_Prostata", "CTV:Prostata_6000", "zaa_CTV_Prostata_6000",
        "CTV_Prostata_gol_6000", "CTV_Prostata_gol", "CTV_Prostata60_a", "CTV_Prostata60_auto"
      ],
      "PTV": [
        "PTV", "PTV_Prostata", "PTV_Prostata_6000", "PTV_Prostata_gol_6000",
        "PTV_Samenblasen_gol_6000", "PTV_Prostata", "PTV:Prostata_6000",
        "PTV_Prostata_gol_6000", "PTV_Prostata_gol", "PTV_Prostata60_a", "PTV_Prostata60_auto"
      ],
      "Bladder": ["Blase", "Bladder", "Blad"],
      "Rectum": ["Rektum", "Rectum", "Colon", "Rect"],
      "FemoralHead_L": ["FemoralHead_L", "Femurkopf_Links", "Femoral Head_Left", "Hüftkopf_Links", "Hüftkopf links"],
      "FemoralHead_R": ["FemoralHead_R", "Femurkopf_Rechts", "Femoral Head_Right", "Hüftkopf_Rechts", "Hüftkopf rechts"],
      "Body": ["Körper", "Body", "Torso"]
    }


def image_to_sitk(array_xyz: np.ndarray, spacing_xyz, origin_xyz, direction=None) -> sitk.Image:
    """Wrap an (x, y, z) array, as pyconvert stores volumes, as a SimpleITK image (z, y, x)."""
    image = sitk.GetImageFromArray(np.transpose(array_xyz, (2, 1, 0)))
    image.SetSpacing([float(v) for v in spacing_xyz])
    image.SetOrigin([float(v) for v in origin_xyz])
    if direction is not None:
        image.SetDirection([float(v) for v in direction])
    return image


def _spacing_xyz(handler) -> list[float]:
    """Voxel spacing in float64 (pyconvert keeps image spacing in float32)."""
    positions = handler.image_positions
    dz = abs(positions[1][2] - positions[0][2])
    dicom_files = getattr(handler, "dicom_files", None)
    if dicom_files:
        row_spacing, column_spacing = dicom_files[0].PixelSpacing
        return [float(column_spacing), float(row_spacing), float(dz)]
    return [float(handler.input_voxel_size[0]), float(handler.input_voxel_size[1]), float(dz)]


def ct_to_sitk(ct: CT) -> sitk.Image:
    """CT handler (DICOM or NIfTI) as a SimpleITK volume in HU, axes (z, y, x)."""
    direction = None
    if ct.dicom_files:
        orientation = ct.dicom_files[0].ImageOrientationPatient
        row_dir, col_dir = np.array(orientation[:3]), np.array(orientation[3:])
        direction = np.concatenate([row_dir, col_dir, np.cross(row_dir, col_dir)])
    return image_to_sitk(ct.image_array, _spacing_xyz(ct), ct.image_positions[0], direction)


def dose_to_sitk(dose: Dose, key: int) -> sitk.Image:
    """One dose of a pyconvert Dose handler (0 = plan dose, n = beam n) as float32 (z, y, x) in Gy."""
    array = dose.dose_distributions[key].astype(np.float32)
    return image_to_sitk(array, dose.input_voxel_size, dose.image_positions[0])


def plan_to_beams(plan: Plan) -> dict[str, tuple[list[Beam], int]]:
    """
    Convert a pyconvert Plan (from RTPLAN or pyconvert's plan JSON) into per-control-point Beams.

    Each control point becomes a Beam: leaf_positions [N, 2] from MLCX, jaw_positions [2] from
    the ASYMY (or Y) jaw, x_jaw_positions [2] from the ASYMX (or X) jaw (None for a beam
    without one), and mu the MU delivered on the way into that control point (zero at the
    first), from pyconvert's normalised cumulative meterset weights. A device omitted at a
    control point keeps its previous position (pyconvert).

    Returns:
        dict[str, tuple[list[Beam], int]]: Keyed by "{SOPInstanceUID}_{BeamNumber}" (the beam's
            1-based position when it has no BeamNumber, as in pyconvert's plan JSON), each value
            is the list of per control-point Beam objects and the planned number of fractions.
    """
    fractions = plan.plan_info.get("Fractions")
    number_of_fractions = int(fractions) if fractions is not None else 1
    parameters = {}
    for index, plan_beam in enumerate(plan.beam_sequence):
        info = plan_beam.beam_info
        meterset = float(plan_beam.beam_meterset)
        iso_x, iso_y, iso_z = (float(v) for v in plan_beam.isocenter)
        collimator_angle = math.radians(float(info["BeamLimitingDeviceAngle"] or 0.0))
        beam_data = []
        old_mu_value = 0.0
        for cp in plan_beam.control_points:
            if not cp.is_active:
                continue
            jaws = cp.get_asym_y() if cp.get_asym_y() is not None else cp.get_pos_data("Y")
            x_jaws = cp.get_asym_x() if cp.get_asym_x() is not None else cp.get_pos_data("X")
            mu_value = meterset * float(cp.cumulative_meterset_weight)
            beam_data.append(Beam(
                gantry_angle=math.radians(cp.gantry_angle),
                collimator_angle=collimator_angle,
                ssd=cp.source_to_surface_distance,
                mu=torch.from_numpy(np.array(mu_value - old_mu_value)),
                leaf_positions=torch.from_numpy(np.asarray(cp.get_mlc_x(), dtype=np.float64)),
                jaw_positions=torch.from_numpy(np.asarray(jaws, dtype=np.float64)),
                x_jaw_positions=None if x_jaws is None else torch.from_numpy(np.asarray(x_jaws, dtype=np.float64)),
                field_size=(400, 400),
                sid=float(info["SourceAxisDistance"]),
                iso_center=(iso_z, iso_y, iso_x),
            ))
            old_mu_value = mu_value
        if beam_data:
            # pyconvert's plan JSON carries no BeamNumber: key those beams by their position instead
            number = info["BeamNumber"] if info.get("BeamNumber") is not None else index + 1
            parameters[f"{plan.uid_set.sop_instance_uid}_{number}"] = (beam_data, number_of_fractions)
    return parameters


def match_structure_names(requested: list[str] | None, available: list[str]) -> dict[str, str]:
    """
    Map requested structure names to available ROI names.

    A requested name matches the available name equal to it (case-insensitive), then the
    first one containing it (so "Rectum" is never "Rectum_W" if both exist), then a
    synonym from ROI_SYNONYM_CONFIG; unmatched names are skipped with a warning. None
    requests every available ROI under its own name.
    """
    if requested is None:
        return {name: name for name in available}

    by_lower = {name.lower(): name for name in available}
    matched_names = {}
    for name in requested:
        if name.lower() in by_lower:
            matched_names[name] = by_lower[name.lower()]
            continue
        candidates = [a for a in available if name.lower() in a.lower()]
        if len(candidates) > 1:
            print(f"Warning: Multiple matches found for '{name}' in RTSTRUCT: {candidates}. Using the first match.")
        if candidates:
            matched_names[name] = candidates[0]
            continue

        synonyms = next((s for canonical, s in ROI_SYNONYM_CONFIG.items() if canonical.lower() == name.lower()), [])
        synonym = next((by_lower[s.lower()] for s in synonyms if s.lower() in by_lower), None)
        if synonym is None:
            print(f"Warning: Structure '{name}' not found in RTSTRUCT and no suitable synonym found. Skipping.")
            continue
        matched_names[name] = synonym
    return matched_names


def load_ct_images(folder_path):
    """
    Load all CT-modality DICOM datasets from a folder.

    Args:
        folder_path (str): Folder containing DICOM files.

    Returns:
        list[pydicom.Dataset]: Datasets of SOP class CT Image Storage (unsorted).
    """
    return DataReader(Path(folder_path), DICOM_module=CT.dicom_module).dcm_files


def load_ct_series(ct_folder):
    """
    Load a CT series into a SimpleITK volume, with each slice rescaled to HU.

    If the folder holds several CT series, the one with the most slices is used.

    Args:
        ct_folder (str): Folder containing CT DICOM files.

    Returns:
        tuple[sitk.Image, pydicom.Dataset]: The CT volume (HU, axes z, y, x) and
            the first (reference) slice dataset.
    """
    ct = max(CT.from_dicom(Path(ct_folder)), key=lambda series: len(series.dicom_files))
    return ct_to_sitk(ct), ct.dicom_files[0]


def fetch_plan_data(plan_path: str) -> dict[str, tuple[list[Beam], int]]:
    """
    Parse an RTPLAN into per-beam control-point Beam objects (see ``plan_to_beams``).

    Args:
        plan_path (str): Path to the RTPLAN DICOM file.

    Returns:
        dict[str, tuple[list[Beam], int]]: Keyed by
            "{SOPInstanceUID}_{BeamNumber}", each value is the list of per
            control-point Beam objects and the planned number of fractions.
    """
    plan = Plan()
    plan.data_path = Path(plan_path)
    plan.source_format = "dicom"
    plan._load_dicom_file(pydicom.dcmread(plan_path))
    return plan_to_beams(plan)


def load_structures(ct_series, ct_folder_path, struct_path, struct_names: list[str] | None = None):
    """
    Load RTSTRUCT ROIs as SimpleITK masks on the CT grid.

    Requested names are matched against available ROI names by ``match_structure_names``.

    Args:
        ct_series (sitk.Image): Reference CT volume (z, y, x) for origin,
            direction and spacing.
        ct_folder_path (str): Folder of the CT series the RTSTRUCT references.
        struct_path (str | None): Path to the RTSTRUCT file; None returns {}.
        struct_names (List[str] | None): Requested structure names; None loads all.

    Returns:
        dict[str, sitk.Image]: Mask images keyed by requested name, each (z, y, x)
            on the CT grid.
    """
    if struct_path is None:
        return {}

    rtstruct = RTSTRUCTBuilder.create_from(dicom_series_path=str(ct_folder_path), rt_struct_path=str(struct_path))
    matched_names = match_structure_names(struct_names, rtstruct.get_roi_names())

    masks = {}
    for req_name, matched_name in matched_names.items():
        mask = sitk.GetImageFromArray(np.transpose(rtstruct.get_roi_mask_by_name(matched_name).astype(np.float32), (2, 1, 0)))
        mask.CopyInformation(ct_series)
        masks[req_name] = mask
    return masks


def load_dose(path):
    """
    Load an RTDOSE file (in Gy, PLAN or BEAM summation) with DoseGridScaling applied.

    Args:
        path (str | Path): Path to the RTDOSE DICOM file.

    Returns:
        tuple[sitk.Image, str]: The scaled dose volume (z, y, x) and a beam name
            built from the referenced RTPLAN SOPInstanceUID (suffixed with the
            referenced beam number when available).
    """
    dataset = pydicom.dcmread(path)
    dose = Dose()
    dose.data_path = Path(path)
    dose.source_format = "dicom"
    dose._load_dicom_files([dataset])

    beam_name = dataset.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID
    if getattr(dataset, "DoseSummationType", None) == "BEAM":
        beam_number = safe_get_beam_number(dataset)
        if beam_number is not None:
            beam_name = f"{beam_name}_{beam_number}"

    return dose_to_sitk(dose, next(iter(dose.dose_distributions))), beam_name


def safe_get_beam_number(ds):
    """
    Safely extract:
    ReferencedRTPlanSequence[0]
      -> ReferencedFractionGroupSequence[0]
         -> ReferencedBeamSequence[0]
            -> ReferencedBeamNumber

    Args:
        ds (pydicom.Dataset): RTDOSE dataset.

    Returns:
        int | None: Referenced beam number, or None if any link is missing.
    """
    try:
        rtplan_seq = getattr(ds, "ReferencedRTPlanSequence", None)
        if not rtplan_seq or len(rtplan_seq) == 0:
            return None

        frac_seq = getattr(rtplan_seq[0], "ReferencedFractionGroupSequence", None)
        if not frac_seq or len(frac_seq) == 0:
            return None

        beam_seq = getattr(frac_seq[0], "ReferencedBeamSequence", None)
        if not beam_seq or len(beam_seq) == 0:
            return None

        return getattr(beam_seq[0], "ReferencedBeamNumber", None)

    except Exception:
        return None
