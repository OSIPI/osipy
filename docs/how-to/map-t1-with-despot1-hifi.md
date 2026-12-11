# How to Map T1 with Flip Angle Correction (DESPOT1-HIFI)

Estimate T1 together with the flip angle scale `k_fa` (actual / nominal flip angle, i.e. relative B1+) from variable flip angle SPGR volumes plus one or more inversion-recovery SPGR (IR-SPGR) volumes.

For why you would use this instead of plain VFA, and what its limits are, see [T1 Mapping and Flip Angle Correction](../explanation/t1-mapping.md).

!!! note "Python API only"

    DESPOT1-HIFI is available through `compute_t1_hifi` and `compute_t1_map(method="hifi")`. It is not yet selectable in the YAML/CLI pipeline config, and `DCEPipeline` does not yet apply `k_fa` in signal-to-concentration conversion.

## Prepare the data

Stack every SPGR and IR-SPGR volume along the fourth dimension, in any order. The volumes must be:

- co-registered to each other, and
- on one intensity scale. Undo any per-series scaling the scanner applied (for example Philips scale slopes) before stacking.

## Describe each volume

Every per-volume argument has one entry per volume, in the order of the fourth dimension. Use `NaN` in the IR-SPGR arguments to mark an SPGR volume.

| Argument | Meaning | SPGR volumes |
|----------|---------|--------------|
| `flip_angles` | Nominal excitation flip angle, degrees | required |
| `tr` | SPGR: repetition time. IR-SPGR: spacing between readout excitations (echo spacing). Milliseconds; one value or one per volume | required |
| `ti` | Delay from the inversion pulse to the **first** readout excitation, ms | `NaN` |
| `n_readout` | Readout excitations per inversion | `NaN` |
| `recovery_delay` | Delay from the end of the readout train to the next inversion, ms | `NaN` |
| `kspace_center` | Position in the readout train where the center of k-space is read, as a fraction: `0` centric, `0.5` linear | `NaN` |

`ti` may differ from the inversion time shown on the scanner console. If your sequence reports the time to the center of k-space, subtract the part of the readout train played before it (`kspace_center * n_readout * tr`). Check the sequence documentation for how its inversion time is defined.

## Run the fit

```python
import numpy as np
from osipy.dce import compute_t1_hifi

nan = np.nan

# stack: (nx, ny, nz, 5) array, 2 IR-SPGR volumes then 3 SPGR volumes
result = compute_t1_hifi(
    signal=stack,
    flip_angles=[5, 5, 2, 5, 12],
    tr=5.4,
    ti=[168, 1068, nan, nan, nan],
    n_readout=[160, 160, nan, nan, nan],
    recovery_delay=[0, 0, nan, nan, nan],
    kspace_center=[0.5, 0.5, nan, nan, nan],
    mask=brain_mask,  # optional
)

t1 = result.t1_map.values    # ms
k_fa = result.b1_map.values  # dimensionless
m0 = result.m0_map.values
valid = result.quality_mask
```

With a `PerfusionDataset`, flip angles and TR default to its acquisition parameters:

```python
from osipy.dce import compute_t1_map

result = compute_t1_map(
    dataset,
    method="hifi",
    ti=[168, 1068, nan, nan, nan],
    n_readout=[160, 160, nan, nan, nan],
    recovery_delay=[0, 0, nan, nan, nan],
    kspace_center=[0.5, 0.5, nan, nan, nan],
)
```

## Check the result

Invalid voxels are `NaN` in every map. A voxel is invalid when:

- any of its volumes is non-finite, or it is outside `mask`;
- the fit ends on a parameter bound (T1, M0 or `k_fa`).

The quality mask applies no goodness-of-fit cutoff. `result.r2_map` holds R² for every fitted voxel so that you can apply your own. Also look at the `k_fa` map: B1+ varies smoothly in space, so a speckled `k_fa` map points to a poorly determined fit rather than to anatomy.

## Fix the flip angle scale

If you already have a B1+ value, fix `k_fa` instead of estimating it. With `fixed_k_fa` the IR-SPGR volumes become optional:

```python
result = compute_t1_hifi(
    signal=spgr_stack,
    flip_angles=[2, 5, 12],
    tr=5.4,
    fixed_k_fa=0.92,
)
```

`fixed_k_fa` is one value for the whole image.

## Common problems

| Symptom | Likely cause |
|---------|--------------|
| `DataValidationError: k_fa cannot be estimated from SPGR volumes alone` | No IR-SPGR volume was marked: every `ti` entry is `NaN`. |
| `DataValidationError: IR-SPGR readout flip angles must be below 90 degrees` | The IR-SPGR model needs a readout flip angle below 90 degrees. |
| Biased T1 and `k_fa` across the whole image | `ti` given to the center of k-space instead of the first readout pulse, or volumes on different intensity scales. |
| Noisy or bimodal T1 at long T1 | The protocol does not determine T1 and `k_fa` separately; see the [explanation](../explanation/t1-mapping.md#limits-of-the-fit). |
