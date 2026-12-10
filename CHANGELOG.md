# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
PyDoseRT uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
This changelog was introduced after releasing version 1.3.0.

## [Unreleased]

### Added
- [pyconvert](https://pypi.org/project/pyconvert/) is now a dependency and reads all DICOM: `load_dicom` and the `dicom_utils` readers keep their signatures and return values, but parse through pyconvert's CT, RTDOSE, RTPLAN and RTSTRUCT handlers. On the GoldAtlas and Umeå cases the loaded CT, masks and beams are bit-identical to 1.5.0 and the dose agrees to 1e-6 Gy; CT loading is about 4x faster.
- `load_case` loads a pyconvert `Case` (or a folder: NIfTI via `Case.from_nifti`, otherwise `Case.from_dicom`) into the same `(Patient, list[BeamSequence])` as `load_dicom`. NIfTI cases with pyconvert headers or a pyconvert ROI config can now be read; a dose stored only per beam is summed.
- `pydosert.data.exporters`: `export_dose_dicom` writes a dose on the patient grid as an RTDOSE referencing an RTPLAN (scaled to the total dose), and `export_nifti` writes CT, dose and masks as NIfTI with pyconvert's headers, which `load_case` reads back.
- `Patient.origin`: the patient-coordinate position (z, y, x) of voxel [0, 0, 0], set by `load_dicom`/`load_case` and moved by `pad_to_cylinder`. Exports need it; the engine does not use it.
- `dicom_utils.match_structure_names`, `plan_to_beams`, `ct_to_sitk`, `dose_to_sitk` and `image_to_sitk`, shared by the DICOM and `Case` paths.
- The PyDoseRT logo, in `assets/logo`.
- X jaws, the jaw pair along leaf travel (DICOM `ASYMX`, or `X` on some Elekta plans): `BeamSequence.x_jaw_positions` `[CP, 2]` (and `Beam.x_jaw_positions` `[2]`), (lower, upper) in mm at the isocentre in the MLC frame, turning with the collimator like the rest of the fluence. With them the `FluenceMapLayer` blocks the fluence outside their opening as it does outside the Y jaws (no transmission, the edge blurred by the source penumbra along leaf travel), so closed leaf pairs leak `mlc_transmission` only inside the X-jaw opening instead of along the whole leaf bank. `to_delivery()` averages two consecutive control points as for the other jaws, and `DoseEngine.forward` / `compute_dose` take them as an optional `x_jaw_positions`. The default is None everywhere, which leaves the dose bit-identical to before; X jaws opened beyond the field give the same dose bit for bit too.

### Changed
- `load_dicom`, `load_case` and `dicom_utils.plan_to_beams` read each control point's X jaws (`ASYMX`, else `X`; inherited from the previous control point when omitted) into `x_jaw_positions`, None for a beam without them. A loaded plan whose X jaws sit inside the field (e.g. Umeå prostate arcs, X jaws about 82 mm) therefore gets less closed-leaf leakage, and a lower low dose, than before; `dataclasses.replace(beams, x_jaw_positions=None)` gives the old dose. Machine configs commissioned or fitted without X jaws (a fitted `mlc_transmission` in particular) may need refitting.
- `rt-utils` is no longer a dependency (pyconvert carries its own RTSTRUCT reader); `pydicom` now requires 3.0 or newer, as pyconvert does.
- RTDOSE files must be in Gy and of `DoseSummationType` PLAN or BEAM, and CT series and dose grids must be axial with uniform slice spacing; pyconvert refuses anything else with an error naming the file instead of loading it wrongly. A CT folder holding several series uses the one with the most slices.

### Fixed
- `load_dicom(struct_names=None)`, its default, crashed instead of loading every structure.
- `load_dicom(dose_path=None)` or `plan_path=None` crashed; they now load no dose or no beams. A `str` path is accepted where a `Path` was required.
- ROI synonyms (e.g. `Bladder` -> `Blase`) only matched all-lowercase ROI names.
- A two-control-point (static) beam put its whole meterset on the first control point, so `to_delivery()` gave it 0 MU. Its MU now sits on the second control point, as for every other beam. Device positions omitted at a control point (step-and-shoot) are inherited from the previous one, metersets are matched to beams by number, and cumulative meterset weights are normalised by `FinalCumulativeMetersetWeight`.
- CT slices are rescaled with their own slope and intercept, and pixel spacing is read as (row, column).
- `load_case` on a pyconvert plan JSON without `BeamNumber` (as in the converted NIfTI cohorts) kept only the last beam: `plan_to_beams` keyed every beam `{uid}_None`, so each arc overwrote the one before. Such beams are now keyed by their 1-based position; on Umeå two-arc cases `load_case` now gives both arcs, identical to `load_dicom` (leaves, jaws, X jaws, MU, gantry angles, isocentre). The DICOM path is unchanged.
- The real-plan smoketest gave a NaN dose: it passed `Patient.get_masked_ct`, which fills -1000 outside the structure, to the engine as a density. It now passes the density inside the External and air (0) outside, and computes what the RTDOSE holds: every arc's delivery segments through a calibrated engine (it took one arc's raw control points, every 4th, uncalibrated). `get_masked_ct` itself is unchanged.
- With jaws given, `FluenceMapLayer` estimated both field sizes for the output-factor table (and the Sc model) from the Y-jaw mask alone, which spans the whole field along leaf travel and was averaged over the wrong axis, so every field read the table at 400 x 400 mm and the table had no effect. Both sizes now come from the aperture's projected profiles (after the leaves, the Y jaws and the X jaws when given), the method already used without jaws: for a rectangular field, its width along leaf travel and its height across the rows. That is what the table is commissioned against: `commissioning_toolkit._simulate_dose_plane_fast` reads it at the equivalent square of the nominal open field, leaves and Y jaws at the same opening, no X jaws. The jaws-only rectangle would be wrong on an Elekta Agility, whose RTPLANs give X jaws at +-200 mm. **Doses change** for every config with an output-factor table when jaws are given (every loaded plan): on Umeå 00065de569 with the `varian_10MV` preset, about +2.9 % everywhere (PTV mean +2.9 %, every dose band +2.9 to +3.1 %) uncalibrated, about +2.5 % after `calibrate()` (whose 10 x 10 field now reads 1.0, not the 400 mm value 0.9959). The no-jaw path is unchanged. Caution: the preset's table is a residual fitted on top of the commissioning's analytic Sc, which the preset does not enable (`sc_source_sigma_mm` unset); with the table alone the phantom output factors (4 x 4 to 40 x 40, 10 cm depth) agree worse than before (k201: median |difference| 1.0 % -> 1.7 %, max 3.1 % -> 5.6 %), and with the Sc enabled as in commissioning about as well as before (median 0.9 %, max 3.8 %).

## [1.5.0]

### Added
- `PencilDepthEngine`, a `DoseEngine` that picks the kernel per pencil (beam's-eye-view column) from that pencil's own radiological depth rather than per depth plane from the central axis's, so oblique and curved skin and off-axis bone get the kernel of their own depth. It interpolates between depth nodes (`depth_nodes_mm`, its cost knob) by depth-binned FFT superposition, at the peak memory of the direct convolution. `DoseEngine` gains one overridable step, `_bev_dose`, for it, and `conv_backend` / `depth_threshold_mm` on the constructor.
- `MachineConfig.electron_contamination` (`[amplitude, sigma_mm, range_mm]`): a contamination-electron term the photon engine adds to the dose, the fluence blurred by a Gaussian and falling off as `exp(-(d/range)^2)` with radiological depth. The pencil kernel is photons only and under-predicts the build-up by an amount that grows with the field size -- against the Umea 10 MV depth doses, 42% against a measured 57% at 1 mm in a 10x10 field, and 42% against 73% in a 20x20. It is None on every preset, so dose is unchanged unless a machine sets it.
- `load_dicom(pad_to_cylinder=True)` pads the axial plane so that no tissue leaves the grid when a slice is rotated about the isocentre, and moves the beams with it. The helpers behind it, `body_cylinder_radius_mm`, `pad_to_cylinder` and `crop_from_cylinder` (which brings dose back to the original grid), are public. Without padding the engine now warns once, on the first dose, how many non-air voxels the rotation drops.
- `BeamWiseConvolutionalLayer(backend="fft")` convolves each depth plane with its kernel by FFT rather than a grouped `conv2d`: same result, but the cost no longer grows with `kernel_size`, so an untruncated kernel is as cheap as a small one. The default stays `"direct"`.
- `pydosert.geometry.conventions` is the single definition of the axis conventions (volume layout, isocentre order/units/origin, gantry rotation plane and direction, units), exported as `pydosert.CONVENTIONS`. Every photon example now opens with the same summary, and `tests/unittests/test_conventions.py` checks each statement against the layer that implements it.
- `IonBeamletBatch` supports indexing (`batch[i]`, slices, index tensors and bool masks, always returning a batch) and `chunks(n)` for walking it in sub-batches. Slices are views, so gradients flow back to the parent.
- `IonDoseEngine` takes `beamlet_chunk_size`, on the constructor or per `compute_dose` call, computing the beamlets in gradient-checkpointed groups. Peak memory becomes flat in the spot count instead of linear (190 MiB at every size from G=64 to G=2048 on a 32x150x32 grid, against 317 MiB to out-of-memory unchunked). The result is unchanged for any chunk size.
- Proton pencil-beam dose calculation. `IonDoseEngine` computes the dose of a batch of ion beamlets on a beam's-eye-view lattice and is differentiable end to end, including an optional `bev_correction` hook for a learned residual model. Supporting types: `IonKernelTable` (commissioned base data in a padded-rectangular `.npz`), `IonBeamletBatch`, `IonMachineConfig`, `fermi_eyges_excess` (heterogeneity-aware multiple-Coulomb-scattering correction, identically zero in water) and the BEV geometry helpers in `pydosert.geometry.bev`. Nothing in the photon pipeline changes.
- `IonKernelCalibration` plus `commissioning/calibrate_ion_kernel_table.py`: learnable per-row residuals over a kernel table, fitted against water-phantom Monte Carlo by backpropagating through the engine. The residuals are exactly zero at initialisation, so an untrained calibration reproduces the input table bit-for-bit.
- `commissioning/conversion/convert_proton_mat_to_npz.py` converts a pyRadPlan/matRad proton machine `.mat` into the kernel-table `.npz`.
- `patient_dose_mask` builds the dose-scoring mask topologically, keeping internal air (trachea, bowel gas, sinuses) that a density threshold would zero. `IonDoseEngine.compute_dose` requires the mask explicitly and applies no threshold of its own.
- `pydosert.exceptions` with the error types the package raises: `ShapeError`, `DeviceDtypeError`, `EngineStateError`, `StructureError` and `GeometryError`, all deriving from `PyDoseRTError` and from the built-in they replace (so `except ValueError` keeps working).
- New composable objective primitives in `pydosert.objectives.losses`: `upper_penalty`, `lower_penalty`, `mean_upper_penalty` and `squared_penalty` (one- and two-sided squared-hinge penalties on voxel doses), plus `geud` for the generalized equivalent uniform dose. `geud` is a reduction rather than a loss, so it composes with the penalties to build EUD objectives (e.g. `upper_penalty(geud(x, 2.5), c)` is a max-EUD constraint).
- New `pydosert.objectives.regularizers` module holding the deliverability regularizers `mus_loss`, `leafs_loss` and `jaws_loss`, each returning a (rate, complexity) pair derived from the machine limits.
- `condition_aperture_pair` and `condition_beam_params` in `pydosert.data.beam` give direct optimization and deep-learning workflows one shared differentiable map from unconstrained variables to physical ordered leaf/jaw pairs and positive MUs. The MU scale is normalized by the control-point count so the raw variables stay ~O(1) regardless of the number of control points.
- New plotting functions: `plot_mu_polar`, `plot_fluence_and_mu`, `plot_dvh`, `plot_profiles` and `plot_kernel`, with the reusable `compute_fluence_maps` and `compute_dvh_curves` helpers behind them.

### Changed
- **Breaking**: `PencilBeamModel.get_pencil_beam` no longer zeroes kernels below 0.5 mm radiological depth; `depth_threshold_mm` defaults to 0. The cutoff zeroed a whole depth plane, so under oblique skin it also zeroed tissue upstream of where the central axis enters. Pass `depth_threshold_mm=0.5` for the old behaviour.
- **Breaking**: `Beam` and `BeamSequence` are frozen dataclasses. Their derive-a-copy methods (`to`, `to_delivery`, `stack`, `__getitem__`) already returned new objects, so rebinding a field was never supported; it now raises `FrozenInstanceError` instead of silently doing nothing -- which on the `Beam` from `seq[0]`, a view into the sequence, was actively misleading. Use `dataclasses.replace`. Autograd is unaffected, and both types are now hashable.
- **Breaking**: the photon engine resolves `device` and `dtype` at construction (explicit value, else the beam template's, else CUDA-if-available / float32) rather than adopting whatever the first input tensor happened to be, and rejects inputs that disagree with `DeviceDtypeError`. A non-floating `dtype` is refused up front.
- **Breaking**: the photon engine, `Patient` and `BeamSequence` raise those types instead of `assert` and bare `Exception`. Asserts disappear under `python -O`, which is exactly when a silent wrong-shape input is worst, and a bare `Exception` cannot be caught selectively. Messages now name the offending value and the way out.
- **Breaking**: the plotting functions have been renamed to a consistent `plot_*` scheme: `print_paper_plot` is now `plot_overview`, `print_comparison_plot` is now `plot_comparison`, and `make_animation` is now `plot_animation`.
- `utils.py` docstrings have been converted to the Google style used elsewhere in the package.
- The example notebooks have been updated to the new objective, conditioning and plotting APIs.

### Fixed
- `BeamSequence.to_delivery` gave each segment the mean of two neighbouring MU increments, which smeared the MU half a segment backwards and dropped half of the last one -- an arc came out 448.66 MU against the plan's 450.36. Each segment now carries the MU delivered between its own two control points.
- The radiological-depth ray caster placed the isocentre at `iso / resolution + 0.5`, half a voxel further along every axis than `FluenceVolumeLayer` and `build_rotation_grids`, so the depth ray ran beside the beam axis whose radiological depth it measures rather than along it. All three now use `iso / resolution`. Dose changes most at field edges and in the entrance region, and a four-field box in water sits twice as close to its isocentre (0.81 mm off, now 0.41 mm).
- `Patient.device` and `Patient.dtype` read the density-image tensor directly; they previously referenced a non-existent `.attenuation.data` attribute and raised.
- `load_structures` returns early when no structure set is given, instead of nesting the whole body in a conditional.

### Removed
- **Breaking**: the ad-hoc loss collection in `pydosert.objectives.losses` has been removed in favour of the composable primitives above: `scale_loss`, `constraint_loss`, `compute_l2_loss`, `dose_loss`, `compute_loss`, `compute_dvh_loss`, `compute_mae_loss`, `leaf_range_loss`, `create_sphere_mask`, `cosine_warmup_scheduler`, `dvh_percentile_objective`, `dvh_volume_objective`, `dvh_percentile_loss_with_threshold`, `dvh_volume_loss_with_threshold`, `dvh_Dp_loss` and `dvh_Vx_loss`.
- **Breaking**: `mus_loss`, `leafs_loss` and `jaws_loss` have moved from `pydosert.objectives.losses` to `pydosert.objectives.regularizers`.
- **Breaking**: the `print_results` and `quick_plot` plotting functions have been removed.
- The unused `get_initial_weights` helper has been removed from `utils.py`.

## [1.4.0]

### Added
- Five new example files are now available through the repository. They are suitable for running in a T4 google colab environment.
- The commissioning process has a new setting for kernel size, this will be used throughout. A known limitation when evaluating the engine with a smaller kernel, but it was shown to work well empirically.
- `compute_dose` now accepts a `beam_chunk_size` argument (also settable on the `DoseEngine` constructor) that processes beams in gradient-checkpointed chunks to lower peak memory on large problems while retaining gradients. The per-chunk beam geometry is cached and reused across calls.
- New `PhotonBaseEngine` base class holding the engine scaffolding (construction, device/dtype handling, input validation, `compute_dose` orchestration, beam chunking with geometry caching, and calibration). New photon engines can subclass it and implement the pipeline hooks (`_initialize_layers`, `_full_geometry`, `_build_chunk_geometry`, `_forward_core`).
### Changed
- `DoseEngine` now subclasses `PhotonBaseEngine` and only implements the pencil-beam pipeline hooks. Its public interface is unchanged.
- Machine/Optimization configurations are now built-in to the package, and easier to access. To get a list of all available presets, run `list_machine_presets()` or `list_optimization_presets()`. All related tests have been updated. 
- Changed commissioning pipeline to use json files
### Fixed
- The correct email adresses are now in the pyproject file.
- An axis flip bug was fixed in the pencil beam model.
- Mask out-of-bounds ray points in RadiologicalDepthLayer instead of clamping
- Align the rad-depth ray rotation center with the align_corners=False convention (+0.5 voxel shift).
- Aspect-correct the affine_grid rotation matrices in build_rotation_grids and rotate_2d_images.
- Removed warning for leaf_widths cloning of tensors.
### Removed
- Three unused examples have been removed.
- **Breaking**: The beam validation layer has been removed, due to serious limitations. The `adjust_values` parameter is no longer available for initializing the dose engine.
- **Breaking**: The calibration of the dose engine no longer requires the beam template. Calibration can also be performed automatically during the initialization of the dose engine using the `auto_calibrate` argument.
- **Breaking**: `compute_dose_sequential` has been removed. Use `compute_dose(..., beam_chunk_size=N)` for memory-efficient, gradient-retaining dose computation (`beam_chunk_size=1` reproduces the old beam-by-beam behaviour).