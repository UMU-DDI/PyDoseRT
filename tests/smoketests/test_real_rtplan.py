from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent.absolute()))
import numpy as np
import pytest
import os
import torch
from pydosert.data import MachineConfig, loaders
from pydosert import DoseEngine
import SimpleITK as sitk


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("kernel_size", [15, 25])
def test_real_rtplan(rtp_data_dir, rtp_struct_path, rtp_dose_path, rtp_plan_path, dtype, kernel_size):
    if not rtp_data_dir.exists():
        pytest.skip(f"Missing case folder: {rtp_data_dir}")

    # Arrange
    expected = 5.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patient, beam_sequences = loaders.load_dicom(
                ct_folder=rtp_data_dir, 
                struct_path=rtp_struct_path,
                dose_path=rtp_dose_path, 
                plan_path=rtp_plan_path, 
                struct_names=["CTV", "PTVT_42.7", "FemoralHead_L", "FemoralHead_R", "Bladder", "External"],
                use_delivery=True,
                )

    patient = patient.to(device).to(dtype)

    # density inside the body, air (0) outside; get_masked_ct fills -1000 outside, which is no density
    ct_volume = torch.where(patient.structures["External"], patient.density_image, 0.0).unsqueeze(0)
    dose_target = patient.get_masked_dose("External").cpu().detach().numpy()

    # every arc's delivery segments, through an engine calibrated to 1 Gy at its reference
    dose_pred = 0.0
    for beam_sequence in beam_sequences:
        beam_sequence = beam_sequence.to(device).to(dtype)
        dose_layer = DoseEngine(machine_config=MachineConfig(preset="varian_10MV"),
                                kernel_size=kernel_size,
                                dose_grid_spacing=patient.resolution,
                                dose_grid_shape=patient.density_image.shape, 
                                beam_template=beam_sequence,
                                device=device,
                                dtype=dtype,
                                auto_calibrate=True)
        with torch.no_grad():
            dose_pred = dose_pred + dose_layer.compute_dose(beam_sequence, density_image=ct_volume, beam_chunk_size=12)[0]
    dose_pred = torch.where(patient.structures["External"], dose_pred, 0.0)
    dose_pred = dose_pred.float().cpu().numpy()

    actual = np.mean(np.abs(dose_target - dose_pred))

    assert expected >= actual, "The dose engine did not perform well enough for real plan."