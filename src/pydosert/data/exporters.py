"""Write PyDoseRT volumes to DICOM and NIfTI through pyconvert."""

from pathlib import Path

import numpy as np
import torch
from pyconvert.handlers.dose import Dose
from pyconvert.handlers.image import CT
from pyconvert.handlers.structure_set import Structure
from pyconvert.uid.set import UIDSet
from pyconvert.utils.grid_data import GridData
from pyconvert.writers.gen_dose import create_dose_dicom
from pydicom.uid import generate_uid

from pydosert.data.patient import Patient


def _grid(patient: Patient) -> tuple[np.ndarray, np.ndarray]:
    """Voxel size and origin of the patient grid in pyconvert's (x, y, z) order."""
    if patient.origin is None:
        raise ValueError("Patient has no origin: load it with load_dicom/load_case or set Patient.origin.")
    return np.array(patient.resolution[::-1], dtype=np.float64), np.array(patient.origin[::-1], dtype=np.float64)


def _to_xyz(volume: torch.Tensor | np.ndarray) -> np.ndarray:
    array = volume.detach().cpu().numpy() if isinstance(volume, torch.Tensor) else np.asarray(volume)
    return np.transpose(array.astype(np.float64), (2, 1, 0))


def _instance_uids(case_uids: UIDSet) -> UIDSet:
    return UIDSet(
        sop_instance_uid=generate_uid(),
        series_instance_uid=generate_uid(),
        study_instance_uid=case_uids.study_instance_uid,
        frame_of_reference_uid=case_uids.frame_of_reference_uid,
    )


def _dose_handler(dose: torch.Tensor | np.ndarray, patient: Patient, beam_number: int, per_fraction: bool) -> Dose:
    voxel_size, origin = _grid(patient)
    scale = patient.number_of_fractions if per_fraction else 1
    handler = Dose()
    handler.grid_data_dict = {beam_number: GridData(_to_xyz(dose) * scale, voxel_size, origin)}
    handler.output_voxel_size = voxel_size
    handler.output_voxel_origin = origin
    return handler


def export_dose_dicom(
    dose: torch.Tensor | np.ndarray,
    patient: Patient,
    rt_plan_path: str | Path,
    output_dir: str | Path,
    output_filename: str | None = None,
    beam_number: int = 0,
    per_fraction: bool = True,
) -> Path:
    """
    Write a dose on the patient grid as an RTDOSE that references an RTPLAN.

    Args:
        dose: Dose [D, H, W] in Gy on the grid of ``patient``, e.g. a DoseEngine output.
        patient: Patient whose resolution and origin place the dose.
        rt_plan_path: RTPLAN the dose belongs to; its patient, study and frame of reference
            are reused. The file is not modified.
        output_dir: Folder to write into.
        output_filename: File name; pyconvert's default when None.
        beam_number: 0 writes a PLAN dose, n the BEAM dose of beam n.
        per_fraction: The dose is per fraction, as ``load_dicom`` returns it, and is multiplied
            by ``patient.number_of_fractions``: an RTDOSE holds the total dose.

    Returns:
        Path: The written file.
    """
    handler = _dose_handler(dose, patient, beam_number, per_fraction)
    written = create_dose_dicom(
        handler,
        beam_ref_number=beam_number,
        rt_plan_path=str(rt_plan_path),
        output_dir=output_dir,
        output_filename=output_filename,
    )
    return Path(written["path"])


def export_nifti(
    patient: Patient,
    output_dir: str | Path,
    dose: torch.Tensor | np.ndarray | None = None,
    per_fraction: bool = True,
) -> None:
    """
    Write a patient's CT, dose and structure masks as NIfTI files with pyconvert's headers.

    Writes ``CT.nii.gz``, ``Dose_0.nii.gz`` (total dose) and ``mask_<name>.nii.gz``, which
    ``load_case(output_dir)`` and pyconvert's ``Case.from_nifti`` read back.

    Args:
        patient: Patient with an origin, e.g. from ``load_dicom`` or ``load_case``.
        output_dir: Folder to write into.
        dose: Dose [D, H, W] in Gy to write instead of ``patient.dose``.
        per_fraction: The dose is per fraction and is multiplied by
            ``patient.number_of_fractions``, as in ``export_dose_dicom``.
    """
    output_dir = Path(output_dir)
    voxel_size, origin = _grid(patient)
    case_uids = UIDSet.generate_new()

    ct = CT()
    ct.grid_data = GridData(_to_xyz(patient._ct_tensor), voxel_size, origin)
    ct.output_voxel_size, ct.output_voxel_origin = voxel_size, origin
    ct.uid_set = _instance_uids(case_uids)
    ct.save_nifti(output_dir)

    dose = patient.dose if dose is None else dose
    if dose is not None:
        dose_handler = _dose_handler(dose, patient, 0, per_fraction)
        dose_handler.uid_set = _instance_uids(case_uids)
        dose_handler.save_nifti(output_dir)

    image_refs = {
        "ReferencedSeriesInstanceUID": ct.uid_set.series_instance_uid,
        "ReferencedFrameOfReferenceUID": case_uids.frame_of_reference_uid,
    }
    structure_uids = _instance_uids(case_uids)
    for number, (name, mask) in enumerate(patient.structures.items(), start=1):
        structure = Structure()
        structure.name = name
        structure.number = number
        structure.grid_data = GridData(_to_xyz(mask), voxel_size, origin)
        structure.output_voxel_size, structure.output_voxel_origin = voxel_size, origin
        structure.save_nifti(output_dir, uid_set=structure_uids, referenced_uids=image_refs)
