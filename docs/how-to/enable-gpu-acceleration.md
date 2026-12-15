# How to Configure GPU/CPU Backend

Set up GPU acceleration or force CPU execution.

The examples use `concentration`, a float array of shape `(x, y, z, t)` in mM, `time`, a float array of shape `(t,)` in seconds, and `aif`, an `osipy.ArterialInputFunction` sampled at `time`.

??? example "Make example data"

    ```python
    import numpy as np

    import osipy

    rng = np.random.default_rng(0)
    time = np.arange(60) * 2.0  # seconds
    artery = osipy.ParkerAIF()(np.clip(time - 10, 0, None)).concentration  # mM, bolus at 10 s
    truth = np.stack([rng.uniform(0.05, 0.4, 256), rng.uniform(0.1, 0.5, 256), rng.uniform(0.01, 0.1, 256)])
    model = osipy.DCE_MODELS.create("extended_tofts")  # parameters: Ktrans, ve, vp
    concentration = model.predict_batch(time, artery, truth, np).T.reshape(8, 8, 4, 60)  # mM, (x, y, z, t)
    concentration[3:5, 3:5, 1:3] = artery  # 8 arterial voxels
    truth_ktrans = truth[0].reshape(8, 8, 4)

    aif = osipy.ArterialInputFunction(time=time, concentration=artery, aif_type=osipy.AIFType.MEASURED)
    ```

## Prerequisites

GPU acceleration needs an NVIDIA GPU with CUDA support, the CUDA toolkit, and the CuPy library.
Install the CuPy package that matches your CUDA version:

```bash
# For CUDA 12.x
pip install cupy-cuda12x

# For CUDA 11.x
pip install cupy-cuda11x

# Or install with osipy GPU extras
pip install osipy[gpu]
```

## Check the Backend

```python
import osipy

print(f"GPU available: {osipy.is_gpu_available()}")
print(f"Current backend: {osipy.get_backend()}")
```

With a usable GPU, the first line is `GPU available: True`. `get_backend()` returns a `GPUConfig` object, not a string.

## Use the GPU

When a GPU is available, osipy uses it. You do not change your code. The result is NumPy arrays:

```python
result = osipy.fit_model("extended_tofts", concentration, aif, time)
print(type(result.parameter_maps["Ktrans"].values))  # <class 'numpy.ndarray'>
```

Fit the full volume in one call. A loop over slices is slower.

You can also pass CuPy arrays. `fit_model()` returns NumPy arrays for NumPy input and for CuPy input.
CuPy input needs the GPU backend. When the CPU is forced, convert the arrays first with `osipy.to_numpy()`.

<!-- no-run: needs a GPU -->
```python
import cupy as cp

result = osipy.fit_model("extended_tofts", cp.asarray(concentration), aif, cp.asarray(time))
```

## Force the CPU

Force the CPU to debug, to compare results, or when the GPU memory is not sufficient.
With a forced CPU, osipy does not accept CuPy input (see [Use the GPU](#use-the-gpu)).

```python
osipy.set_backend(osipy.GPUConfig(force_cpu=True))
print(osipy.get_backend().force_cpu)  # True
```

To go back to the default, call `osipy.set_backend(osipy.GPUConfig())`.

To force the CPU for a full script without a change of the code, set the environment variable `OSIPY_FORCE_CPU`:

```bash
export OSIPY_FORCE_CPU=1
python your_script.py
```

## Configure GPU Settings

Change only the field that you need.

```python
osipy.set_backend(osipy.GPUConfig(gpu_dtype="float64"))
```

The fitters divide the voxels into chunks, thus you do not need to divide a large dataset yourself.

- On the CPU, a chunk has `default_batch_size` voxels (default 10000). Use a smaller value to use less memory.
- On the GPU, the `lm` fitter sets the chunk size from the properties of the device. `default_batch_size` has no effect there.
- On the GPU, the fit uses the data type `gpu_dtype` (default `"float32"`). Set `gpu_dtype="float64"` for more precision. `float32` uses half the memory. On the CPU, the fit is always in float64. A cast of the input array does not change the data type of the fit.
- `device_id` does not select the GPU that does the computation. osipy uses it only to read the properties of the device. The arrays go to the current CuPy device.

To compute on a different GPU, make it the current CuPy device. The example needs a second CUDA device:

<!-- no-run: needs a second GPU -->
```python
with cp.cuda.Device(1):
    result = osipy.fit_model("extended_tofts", concentration, aif, time)
```

## Compare CPU and GPU Results

```python
import numpy as np

osipy.set_backend(osipy.GPUConfig(force_cpu=True))
ktrans_cpu = osipy.fit_model("extended_tofts", concentration, aif, time).parameter_maps["Ktrans"].values

osipy.set_backend(osipy.GPUConfig())
ktrans_gpu = osipy.fit_model("extended_tofts", concentration, aif, time).parameter_maps["Ktrans"].values

print(f"Max difference: {np.abs(ktrans_cpu - ktrans_gpu).max():.1e} 1/min")
```

On the example data with a GPU, the output is `Max difference: 2.8e-08 1/min`.
This difference is small against the Ktrans values of the data (0.05 to 0.4 1/min).
Without a GPU, or with `OSIPY_FORCE_CPU=1`, the two fits run on the CPU and the difference is 0.

## Monitor GPU Memory

`mem_info` gives the free memory and the total memory of the device.
The memory pool numbers are the memory that CuPy holds, not the memory of the device.

<!-- no-run: needs a GPU -->
```python
free, total = cp.cuda.Device().mem_info
print(f"Device: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB")

mempool = cp.get_default_memory_pool()
print(f"CuPy pool: {mempool.used_bytes() / 1e9:.2f} GB used, {mempool.total_bytes() / 1e9:.2f} GB held")

mempool.free_all_blocks()  # give the unused blocks back to the device
```

## Troubleshooting

### CUDA Out of Memory

osipy moves all voxels of the mask to the GPU before the fit.
Free the unused blocks of the CuPy pool (see [Monitor GPU Memory](#monitor-gpu-memory)) and fit again.
If the memory is not sufficient with `gpu_dtype="float32"`, fit on the CPU (see [Force the CPU](#force-the-cpu)).

### CuPy Import Error

Make sure that the CuPy package matches the CUDA version that `nvidia-smi` shows:

```bash
nvidia-smi

# Example: CUDA 11 with the package for CUDA 12 installed
pip uninstall cupy-cuda12x
pip install cupy-cuda11x
```

### Slow First Run

CuPy compiles its kernels at the first use. Thus the first fit of a session is slower than the subsequent fits.

## See Also

- [The xp Abstraction Pattern](../explanation/xp-abstraction.md)
