# The xp Abstraction Pattern

osipy runs the same numerical code on CPU (NumPy) and GPU (CuPy) using the `xp = get_array_module()` pattern.

## The Problem

MRI perfusion analysis runs iterative fits, matrix operations and convolutions on thousands to millions of voxels.
A GPU can accelerate this computation.
NumPy works on the CPU. CuPy works on the GPU and mirrors the NumPy API.
It is not practical to maintain two codebases, one for each library.

## The Solution: xp Abstraction

### Core Idea

Code that calls `np.exp` runs only on the CPU, and code that calls `cp.exp` runs only on the GPU.
A function that follows the xp pattern gets the array module from its inputs, and uses that module for each array operation.
The same function then runs on NumPy arrays and on CuPy arrays.

### How It Works

`get_array_module()` applies these rules in order:

1. If the backend is forced to the CPU, it returns NumPy. The environment variable `OSIPY_FORCE_CPU=1` and `GPUConfig(force_cpu=True)` force the CPU.
2. If CuPy is not installed, it returns NumPy.
3. If one or more of the inputs is a CuPy array (GPU), it returns CuPy. The position of the array in the arguments has no effect.
4. In all other cases, it returns NumPy.

## The Pattern in Practice

### Required Structure

Every numerical function in osipy follows this pattern:

```python
from osipy.common.backend.array_module import get_array_module

def sum_squared_residuals(signal, time, amplitude, rate):
    """Return the sum of squared residuals of an exponential curve."""
    # First line: get the array module from the inputs.
    xp = get_array_module(signal, time)

    # All array operations use xp.
    predicted = amplitude * xp.exp(-rate * time)
    return xp.sum((signal - predicted) ** 2, axis=-1)
```

A NumPy function has the same name in `xp`. Thus `np.exp()` becomes `xp.exp()`, and `np.linalg.*` becomes `xp.linalg.*`.

### Replacements for SciPy

SciPy functions do not accept CuPy arrays, and SciPy is not a dependency of osipy. Use these replacements:

| Instead of | Use |
|------------|-----|
| `scipy.optimize` | `LevenbergMarquardtFitter` (`osipy/common/fitting/least_squares.py`) |
| `scipy.linalg` | `xp.linalg.*` |
| `scipy.ndimage` | xp-based filtering or FFT convolution |
| `scipy.interpolate` | xp-based interpolation |
| `scipy.integrate` | `xp.trapezoid()` |

## Exceptions to the Pattern

Direct use of NumPy is correct in these cases:

- Type hints: `numpy.typing.NDArray` does no operation at run time.
- Constants: `np.pi` and `np.inf` are numbers, not array operations. For example, `xp.sin(angle * np.pi / 180)` is correct.
- File I/O and plots: nibabel, pydicom and matplotlib use NumPy arrays.

### When to Convert

Convert at the boundaries of the numerical code. `to_gpu()` moves an array to the GPU after it is loaded, and `to_numpy()` moves a result to the CPU before it is saved or plotted.
In this function, `process` is a function that follows the xp pattern:

```python
import nibabel as nib

from osipy.common.backend import is_gpu_available, to_gpu, to_numpy

def load_and_process(filename):
    img = nib.load(filename)
    data = img.get_fdata()  # NumPy array

    data_gpu = to_gpu(data) if is_gpu_available() else data
    result = process(data_gpu)

    result_cpu = to_numpy(result)
    nib.save(nib.Nifti1Image(result_cpu, img.affine), "output.nii.gz")
```

## Why This Matters

### Performance Impact

The speedup from a GPU depends on the size of the data, the GPU model and the code path. Only the code paths that follow the xp pattern can run on the GPU.

### Code Maintainability

One codebase runs on the CPU of a laptop and on a GPU. The algorithm is the same on the two backends, and it is verified on the two.

## Common Mistakes

A direct NumPy call in a function that has `xp`. The call fails when the input is a CuPy array:

```diff
- result = np.maximum(data, 0)
+ result = xp.maximum(data, 0)
```

A new array from NumPy in a function that has `xp`. The new array and the data are then on different backends:

```diff
- mask = np.zeros(data.shape, dtype=bool)
+ mask = xp.zeros(data.shape, dtype=bool)
```

A SciPy function. SciPy does not accept CuPy arrays (see [Replacements for SciPy](#replacements-for-scipy)):

```diff
- result = scipy.optimize.minimize(objective, x0)
+ result = LevenbergMarquardtFitter().fit_image(bound_model, data, mask)
```

## Testing xp Code

`tests/integration/test_gpu_equivalence.py` compares the CPU results and the GPU results. It is skipped when CuPy is not installed.
Add a case to it when you add a numerical path. See [Tests for a component](../contributing.md#tests-for-a-component).

## See Also

- [Architecture Overview](architecture.md)
- [How to Enable GPU Acceleration](../how-to/enable-gpu-acceleration.md)
