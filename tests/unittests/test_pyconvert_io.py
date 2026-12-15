"""Loading and writing through pyconvert, on synthetic data (no DICOM cohort needed)."""

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.absolute()))

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
import torch
from pyconvert.handlers.plan.plan_handler import Plan
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, RTPlanStorage, generate_uid

from pydosert.data import Beam, BeamSequence, Patient
from pydosert.data.exporters import export_dose_dicom, export_nifti
from pydosert.data.loaders import _build_patient, _pad_patient_to_cylinder, load_case
from pydosert.data.utils.dicom_utils import fetch_plan_data, load_dose, match_structure_names, plan_to_beams
from pydosert.utils.utils import export_plan

N_LEAVES = 4
ISO_XYZ = (10.0, -20.0, 30.0)
METERSET = 150.0
FRACTIONS = 5


def _device(device_type: str, positions: list[float]) -> Dataset:
    ds = Dataset()
    ds.RTBeamLimitingDeviceType = device_type
    ds.LeafJawPositions = positions
    return ds


def _control_point(index: int, gantry: float, weight: float, leaves: list[float] | None,
                   x_jaw: tuple[str, list[float]] | None = ("ASYMX", [-50.0, 50.0])) -> Dataset:
    cp = Dataset()
    cp.ControlPointIndex = index
    cp.GantryAngle = gantry
    cp.CumulativeMetersetWeight = weight
    cp.SourceToSurfaceDistance = 950.0
    if index == 0:
        cp.GantryRotationDirection = "CW"
        cp.BeamLimitingDeviceAngle = 90.0
        cp.IsocenterPosition = list(ISO_XYZ)
        cp.NominalBeamEnergy = 6
    if leaves is not None:
        devices = [_device("ASYMY", [-40.0, 45.0]), _device("MLCX", leaves)]
        if x_jaw is not None:
            devices.insert(0, _device(*x_jaw))
        cp.BeamLimitingDevicePositionSequence = Sequence(devices)
    return cp


def _beam(number: int, control_points: list[Dataset]) -> Dataset:
    beam = Dataset()
    beam.BeamNumber = number
    beam.BeamName = f"B{number}"
    beam.BeamType = "DYNAMIC"
    beam.RadiationType = "PHOTON"
    beam.TreatmentDeliveryType = "TREATMENT"
    beam.SourceAxisDistance = 1000.0
    beam.TreatmentMachineName = "Synthetic"
    mlc = Dataset()
    mlc.RTBeamLimitingDeviceType = "MLCX"
    mlc.NumberOfLeafJawPairs = N_LEAVES
    mlc.LeafPositionBoundaries = [-20.0, -10.0, 0.0, 10.0, 20.0]
    beam.BeamLimitingDeviceSequence = Sequence([
        _device("ASYMX", []), _device("ASYMY", []), mlc,
    ])
    for device in beam.BeamLimitingDeviceSequence[:2]:
        del device.LeafJawPositions
        device.NumberOfLeafJawPairs = 1
    beam.NumberOfControlPoints = len(control_points)
    beam.FinalCumulativeMetersetWeight = 1.0
    beam.ControlPointSequence = Sequence(control_points)
    return beam


@pytest.fixture
def plan_path(tmp_path: Path) -> Path:
    """An RTPLAN with a 3-CP arc (its middle CP inherits the device positions) and a 2-CP static field."""
    arc = _beam(1, [
        _control_point(0, 0.0, 0.0, [-5.0, -6.0, -7.0, -8.0, 5.0, 6.0, 7.0, 8.0]),
        _control_point(1, 10.0, 0.25, None),
        _control_point(2, 20.0, 1.0, [-1.0, -2.0, -3.0, -4.0, 1.0, 2.0, 3.0, 4.0], ("ASYMX", [-30.0, 40.0])),
    ])
    static = _beam(2, [
        _control_point(0, 90.0, 0.0, [-9.0] * N_LEAVES + [9.0] * N_LEAVES),
        _control_point(1, 90.0, 1.0, None),
    ])
    return _write_plan(tmp_path / "rtplan.dcm", [arc, static])


def _write_plan(path: Path, beams: list[Dataset]) -> Path:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTPlanStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = RTPlanStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTPLAN"
    ds.PatientID = "SYNTH"
    ds.PatientName = "Synthetic^Patient"
    ds.PatientSex = "O"
    ds.PatientBirthDate = ""
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.StudyDate, ds.StudyTime, ds.StudyID, ds.SeriesNumber = "20260101", "120000", "1", 1
    ds.RTPlanLabel = "synthetic"
    group = Dataset()
    group.FractionGroupNumber = 1
    group.NumberOfFractionsPlanned = FRACTIONS
    group.NumberOfBeams = len(beams)
    refs = []
    for number in range(1, len(beams) + 1):
        ref = Dataset()
        ref.ReferencedBeamNumber = number
        ref.BeamMeterset = METERSET
        refs.append(ref)
    group.ReferencedBeamSequence = Sequence(refs)
    ds.FractionGroupSequence = Sequence([group])
    setups = []
    for number in range(1, len(beams) + 1):
        setup = Dataset()
        setup.PatientSetupNumber = number
        setup.PatientPosition = "HFS"
        setups.append(setup)
    ds.PatientSetupSequence = Sequence(setups)
    ds.BeamSequence = Sequence(beams)
    for beam in ds.BeamSequence:
        beam.ReferencedPatientSetupNumber = beam.BeamNumber

    ds.save_as(path, enforce_file_format=True)
    return path


@pytest.fixture
def patient() -> Patient:
    rng = np.random.default_rng(0)
    shape = (6, 8, 10)
    ct = torch.from_numpy(rng.uniform(-1000.0, 1500.0, shape))
    dose = torch.from_numpy(rng.uniform(0.0, 2.0, shape).astype(np.float32))
    body = torch.zeros(shape, dtype=torch.bool)
    body[1:5, 2:6, 3:8] = True
    return Patient(ct_tensor=ct, dose=dose, structures={"Body": body, "PTV": body & (ct > 0)},
                   resolution=(3.0, 2.5, 2.0), number_of_fractions=FRACTIONS, origin=(-7.5, -10.0, -9.0))


def test_match_structure_names():
    available = ["Blase", "PTV_Prostata", "z_opt_PTV", "External"]
    assert match_structure_names(None, available) == {name: name for name in available}
    assert match_structure_names(["Bladder", "ptv", "Rectum"], available) == {
        "Bladder": "Blase",       # synonym, matched case-insensitively
        "ptv": "PTV_Prostata",    # substring, first match
    }
    # an exact name wins over an earlier ROI that only contains it
    assert match_structure_names(["Rectum"], ["Rectum_W", "Rectum"]) == {"Rectum": "Rectum"}


def test_fetch_plan_data_arc(plan_path):
    plans = fetch_plan_data(plan_path)
    assert len(plans) == 2
    key = next(k for k in plans if k.endswith("_1"))
    beams, fractions = plans[key]
    assert fractions == FRACTIONS
    assert len(beams) == 3

    seq = BeamSequence.from_beams(beams)
    np.testing.assert_allclose(seq.mus.numpy(), [0.0, 0.25 * METERSET, 0.75 * METERSET])
    np.testing.assert_allclose(np.degrees(seq.gantry_angles.numpy()), [0.0, 10.0, 20.0])
    np.testing.assert_allclose(np.degrees(seq.collimator_angles.numpy()), 90.0)
    assert seq.leaf_positions.shape == (3, N_LEAVES, 2)
    np.testing.assert_allclose(seq.leaf_positions[0, :, 0].numpy(), [-5.0, -6.0, -7.0, -8.0])
    np.testing.assert_allclose(seq.leaf_positions[1].numpy(), seq.leaf_positions[0].numpy())   # inherited
    np.testing.assert_allclose(seq.jaw_positions.numpy(), [[-40.0, 45.0]] * 3)
    np.testing.assert_allclose(seq.x_jaw_positions.numpy(), [[-50.0, 50.0], [-50.0, 50.0], [-30.0, 40.0]])
    np.testing.assert_allclose(seq.to_delivery().x_jaw_positions.numpy(), [[-50.0, 50.0], [-40.0, 45.0]])
    assert seq.iso_center == ISO_XYZ[::-1]
    assert seq.sid == 1000.0


def test_fetch_plan_data_x_jaws_named_x_or_absent(tmp_path):
    """Symmetric-type "X" jaws are read as ASYMX; a beam without X jaws has x_jaw_positions None."""
    leaves = [-5.0] * N_LEAVES + [5.0] * N_LEAVES
    named_x = _beam(1, [_control_point(0, 0.0, 0.0, leaves, ("X", [-60.0, 70.0])),
                        _control_point(1, 10.0, 1.0, None)])
    without = _beam(2, [_control_point(0, 0.0, 0.0, leaves, None),
                        _control_point(1, 10.0, 1.0, None)])
    plans = fetch_plan_data(_write_plan(tmp_path / "rtplan.dcm", [named_x, without]))
    seq_x = BeamSequence.from_beams(plans[next(k for k in plans if k.endswith("_1"))][0])
    seq_none = BeamSequence.from_beams(plans[next(k for k in plans if k.endswith("_2"))][0])
    np.testing.assert_allclose(seq_x.x_jaw_positions.numpy(), [[-60.0, 70.0]] * 2)
    assert seq_none.x_jaw_positions is None
    np.testing.assert_allclose(seq_none.jaw_positions.numpy(), [[-40.0, 45.0]] * 2)


def test_plan_json_keeps_x_jaws(plan_path, tmp_path):
    """The Case path (pyconvert plan JSON, as load_case reads it) gives the same X jaws as the RTPLAN."""
    (plan,) = Plan.from_dicom(plan_path.parent)
    plan.save_json(tmp_path / "json")
    from_json = plan_to_beams(Plan.from_json(tmp_path / "json" / "plan.json"))
    from_dicom = fetch_plan_data(plan_path)
    arc_json = next(beams for beams, _ in from_json.values() if len(beams) == 3)
    arc_dicom = next(beams for beams, _ in from_dicom.values() if len(beams) == 3)
    assert torch.equal(BeamSequence.from_beams(arc_json).x_jaw_positions,
                       BeamSequence.from_beams(arc_dicom).x_jaw_positions)


def test_export_plan_writes_y_jaws_to_asymy_and_x_jaws_to_asymx(plan_path, tmp_path):
    """export_plan followed by fetch_plan_data gives back the jaws, each pair in its own device."""
    plans = fetch_plan_data(plan_path)
    seq = BeamSequence.from_beams(plans[next(k for k in plans if k.endswith("_1"))][0])
    seq = replace(seq,
                  jaw_positions=torch.tensor([[-11.0, 12.0], [-13.0, 14.0], [-15.0, 16.0]], dtype=torch.float64),
                  x_jaw_positions=torch.tensor([[-21.0, 22.0], [-23.0, 24.0], [-25.0, 26.0]], dtype=torch.float64))
    out = tmp_path / "exported.dcm"
    export_plan([seq], plan_path, out, beam_number="1")

    plans = fetch_plan_data(out)
    back = BeamSequence.from_beams(plans[next(k for k in plans if k.endswith("_1"))][0])
    # control point 1 holds no device positions in the template, so it inherits control point 0's
    np.testing.assert_allclose(back.jaw_positions.numpy(), [[-11.0, 12.0], [-11.0, 12.0], [-15.0, 16.0]])
    np.testing.assert_allclose(back.x_jaw_positions.numpy(), [[-21.0, 22.0], [-21.0, 22.0], [-25.0, 26.0]])
    np.testing.assert_allclose(back.mus.numpy(), seq.mus.numpy())


def test_static_field_delivers_its_meterset(plan_path):
    plans = fetch_plan_data(plan_path)
    beams, _ = plans[next(k for k in plans if k.endswith("_2"))]
    seq = BeamSequence.from_beams(beams)
    np.testing.assert_allclose(seq.mus.numpy(), [0.0, METERSET])
    np.testing.assert_allclose(seq.to_delivery().mus.numpy(), [METERSET])


def test_export_dose_dicom_roundtrip(patient, plan_path, tmp_path):
    path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "out")
    image, name = load_dose(path)

    total = patient.dose.numpy() * FRACTIONS
    scaling = total.max() / (2 ** 16 - 1)
    np.testing.assert_allclose(sitk.GetArrayFromImage(image), total, atol=scaling)
    np.testing.assert_allclose(image.GetSpacing(), patient.resolution[::-1])
    np.testing.assert_allclose(image.GetOrigin(), patient.origin[::-1])
    assert name == str(pydicom.dcmread(plan_path).SOPInstanceUID)


def test_nifti_roundtrip(patient, tmp_path):
    export_nifti(patient, tmp_path)
    loaded, beams = load_case(tmp_path, crop_volume=False, new_spacing=patient.resolution, device="cpu")

    assert beams == []
    np.testing.assert_allclose(loaded.origin, patient.origin, atol=1e-4)
    np.testing.assert_allclose(loaded._ct_tensor.numpy(), patient._ct_tensor.numpy(), atol=1e-3)
    np.testing.assert_allclose(loaded.dose.numpy(), patient.dose.numpy() * FRACTIONS, rtol=1e-6)
    assert set(loaded.structures) == set(patient.structures)
    for name, mask in patient.structures.items():
        assert torch.equal(loaded.structures[name], mask)


def test_padding_keeps_isocentre_in_place(patient):
    seq = BeamSequence.from_beams([
        Beam.create(0.0, number_of_leaf_pairs=N_LEAVES, iso_center=(9.0, 8.0, 3.0), device="cpu")
    ])
    padded, (padded_seq,) = _pad_patient_to_cylinder(patient, [seq])
    assert padded.dose.shape != patient.dose.shape
    before = np.add(patient.origin, seq.iso_center)
    after = np.add(padded.origin, padded_seq.iso_center)
    np.testing.assert_allclose(after, before)


def _add_referenced_beam(dose_path: Path, beam_number: int, summation_type: str) -> None:
    ds = pydicom.dcmread(dose_path)
    ds.DoseSummationType = summation_type
    ref_beam = Dataset()
    ref_beam.ReferencedBeamNumber = beam_number
    ref_fg = Dataset()
    ref_fg.ReferencedFractionGroupNumber = 1
    ref_fg.ReferencedBeamSequence = Sequence([ref_beam])
    ds.ReferencedRTPlanSequence[0].ReferencedFractionGroupSequence = Sequence([ref_fg])
    ds.save_as(dose_path)


def test_load_dose_plan_summation_ignores_referenced_beam_number(patient, plan_path, tmp_path):
    dose_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "plan_dose")
    _add_referenced_beam(dose_path, beam_number=2, summation_type="PLAN")

    _, name = load_dose(dose_path)
    assert name == str(pydicom.dcmread(plan_path).SOPInstanceUID)


def test_load_dose_beam_summation_keeps_beam_number(patient, plan_path, tmp_path):
    dose_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "beam_dose")
    _add_referenced_beam(dose_path, beam_number=2, summation_type="BEAM")

    _, name = load_dose(dose_path)
    assert name == f"{pydicom.dcmread(plan_path).SOPInstanceUID}_2"


def test_build_patient_multi_arc_with_plan_dose_keeps_all_arcs(patient, plan_path, tmp_path):
    dose_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "plan_dose")
    _add_referenced_beam(dose_path, beam_number=2, summation_type="PLAN")
    dose_img, plan_ref = load_dose(dose_path)
    plans = fetch_plan_data(plan_path)
    ct_img = sitk.GetImageFromArray(patient._ct_tensor.numpy())
    ct_img.SetSpacing(patient.resolution[::-1])
    ct_img.SetOrigin(patient.origin[::-1])

    _, seqs = _build_patient(
        ct_img, {}, {plan_ref: dose_img}, plans,
        use_delivery=False, new_spacing=patient.resolution,
        crop_volume=False, pad_to_cylinder=False, device="cpu", dtype=torch.float32,
    )
    assert len(seqs) == 2


def test_build_patient_multi_beam_doses_keeps_all_arcs_and_sums_dose(patient, plan_path, tmp_path):
    d1_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "beam1")
    d2_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "beam2")
    _add_referenced_beam(d1_path, beam_number=1, summation_type="BEAM")
    _add_referenced_beam(d2_path, beam_number=2, summation_type="BEAM")

    d1_img, ref1 = load_dose(d1_path)
    d2_img, ref2 = load_dose(d2_path)
    plans = fetch_plan_data(plan_path)
    ct_img = sitk.GetImageFromArray(patient._ct_tensor.numpy())
    ct_img.SetSpacing(patient.resolution[::-1])
    ct_img.SetOrigin(patient.origin[::-1])

    built, seqs = _build_patient(
        ct_img, {}, {ref1: d1_img, ref2: d2_img}, plans,
        use_delivery=False, new_spacing=patient.resolution,
        crop_volume=False, pad_to_cylinder=False, device="cpu", dtype=torch.float32,
    )
    assert len(seqs) == 2
    np.testing.assert_allclose(built.dose.numpy(), patient.dose.numpy() * 2, atol=1e-3)


def test_build_patient_single_beam_dose_filters_to_matching_arc(patient, plan_path, tmp_path):
    d2_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "beam2")
    _add_referenced_beam(d2_path, beam_number=2, summation_type="BEAM")

    d2_img, ref2 = load_dose(d2_path)
    plans = fetch_plan_data(plan_path)
    ct_img = sitk.GetImageFromArray(patient._ct_tensor.numpy())
    ct_img.SetSpacing(patient.resolution[::-1])
    ct_img.SetOrigin(patient.origin[::-1])

    _, seqs = _build_patient(
        ct_img, {}, {ref2: d2_img}, plans,
        use_delivery=False, new_spacing=patient.resolution,
        crop_volume=False, pad_to_cylinder=False, device="cpu", dtype=torch.float32,
    )
    assert len(seqs) == 1
    assert len(seqs[0].mus) == 2  # static field (beam 2) has 2 control points vs 3 for dynamic arc 1


def test_build_patient_plan_dose_filters_to_matching_plan_uid(patient, plan_path, tmp_path):
    dose_path = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "plan_dose")
    _add_referenced_beam(dose_path, beam_number=2, summation_type="PLAN")
    dose_img, plan_ref = load_dose(dose_path)

    plans = fetch_plan_data(plan_path)
    # Add an unrelated plan with a different UID and different fraction count
    first_beams, _ = next(iter(plans.values()))
    plans["1.2.3.4.5.9999_1"] = (first_beams, 5)

    ct_img = sitk.GetImageFromArray(patient._ct_tensor.numpy())
    ct_img.SetSpacing(patient.resolution[::-1])
    ct_img.SetOrigin(patient.origin[::-1])

    built, seqs = _build_patient(
        ct_img, {}, {plan_ref: dose_img}, plans,
        use_delivery=False, new_spacing=patient.resolution,
        crop_volume=False, pad_to_cylinder=False, device="cpu", dtype=torch.float32,
    )
    assert len(seqs) == 2
    assert built.number_of_fractions == FRACTIONS


def test_build_patient_drops_unrelated_and_duplicate_doses(patient, plan_path, tmp_path):
    """Only doses of the selected plan are summed, and a plan-level dose wins over the
    beam-level doses of the same plan (both present would double count)."""
    plan_dose = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "plan")
    beam_dose = export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "beam1")
    _add_referenced_beam(plan_dose, beam_number=1, summation_type="PLAN")
    _add_referenced_beam(beam_dose, beam_number=1, summation_type="BEAM")
    plan_img, plan_ref = load_dose(plan_dose)
    beam_img, beam_ref = load_dose(beam_dose)
    other_img, _ = load_dose(export_dose_dicom(patient.dose, patient, plan_path, tmp_path / "other"))
    doses = {plan_ref: plan_img, beam_ref: beam_img, "1.2.3.4.5.9999": other_img}

    ct_img = sitk.GetImageFromArray(patient._ct_tensor.numpy())
    ct_img.SetSpacing(patient.resolution[::-1])
    ct_img.SetOrigin(patient.origin[::-1])
    built, seqs = _build_patient(
        ct_img, {}, doses, fetch_plan_data(plan_path),
        use_delivery=False, new_spacing=patient.resolution,
        crop_volume=False, pad_to_cylinder=False, device="cpu", dtype=torch.float32,
    )
    assert len(seqs) == 2
    np.testing.assert_allclose(built.dose.numpy(), patient.dose.numpy(), atol=1e-3)


def test_plan_json_loads_every_beam(plan_path, tmp_path):
    """A plan JSON without BeamNumber (as in the converted cohorts) still loads every beam."""
    (plan,) = Plan.from_dicom(plan_path.parent)
    plan.save_json(tmp_path / "json")
    plan_dict = json.loads((tmp_path / "json" / "plan.json").read_text())
    for beam in plan_dict["BeamSequence"]:
        beam.pop("BeamNumber", None)
    from_json = Plan.from_json(plan_dict=plan_dict)
    assert all(b.beam_info.get("BeamNumber") is None for b in from_json.beam_sequence)
    plans = plan_to_beams(from_json)
    assert len(plans) == 2
    seqs = sorted((BeamSequence.from_beams(beams) for beams, _ in plans.values()), key=len)
    assert [len(s) for s in seqs] == [2, 3]
    np.testing.assert_allclose(seqs[0].mus.numpy(), [0.0, METERSET])
    np.testing.assert_allclose(seqs[1].mus.numpy(), [0.0, 0.25 * METERSET, 0.75 * METERSET])
