# Understanding DSC Deconvolution

DSC-MRI uses deconvolution to extract perfusion parameters from the measured signal.

## The Measurement

DSC-MRI tracks a gadolinium bolus through brain tissue using T2*-weighted imaging. The signal drops as contrast passes through:

![DSC signal-time curve showing signal drop during gadolinium bolus passage.](../assets/figures/dsc_signal_drop.png)

## From Signal to Concentration

### T2* Signal Model

Gadolinium causes T2* shortening:

$$
S(t) = S_0 \cdot e^{-TE \cdot \Delta R_2^*(t)}
$$

Solving for ΔR2*:

$$
\Delta R_2^*(t) = -\frac{1}{TE} \ln\left(\frac{S(t)}{S_0}\right)
$$

### Concentration Relationship

ΔR2* is proportional to contrast concentration:

$$
\Delta R_2^*(t) = r_2^* \cdot C(t)
$$

Where r2* is the transverse relaxivity. The default of `delta_r2_to_concentration` is 32 s⁻¹mM⁻¹ at 1.5 T. The function scales this value linearly with the field strength.

## The Indicator Dilution Problem

### Tissue Response

The tissue concentration C(t) is the convolution of the arterial input function (AIF) with a tissue response:

$$
C(t) = CBF \cdot \left[ C_{AIF}(t) \otimes R(t) \right]
$$

Where R(t) is the **residue function** (fraction of contrast remaining in tissue).

### What is the Residue Function?

R(t) describes how contrast leaves tissue:

![Residue function R(t) decaying from 1 toward 0, with MTT marked.](../assets/figures/dsc_residue_function.png)

- R(0) = 1: All contrast is present initially
- R(∞) = 0: Eventually all contrast leaves
- Shape depends on vasculature

## The Deconvolution Problem

### Forward Problem (Easy)

Given CBF, AIF, and R(t), calculate C(t):

$$
C(t) = CBF \cdot \int_0^t C_{AIF}(\tau) \cdot R(t-\tau) d\tau
$$

### Inverse Problem (Hard)

Given C(t) and AIF, find CBF and R(t):

$$
R(t) = \frac{1}{CBF} \cdot \text{deconvolution}[C(t), C_{AIF}(t)]
$$

This is **ill-posed**: small noise causes large errors.

## Matrix Formulation

### Discrete Convolution

In discrete form, convolution becomes matrix multiplication:

$$
\mathbf{C} = CBF \cdot \mathbf{A} \cdot \mathbf{R}
$$

Where:

$$
\mathbf{A} = \begin{pmatrix}
C_{AIF}(0) & 0 & 0 & \cdots \\
C_{AIF}(1) & C_{AIF}(0) & 0 & \cdots \\
C_{AIF}(2) & C_{AIF}(1) & C_{AIF}(0) & \cdots \\
\vdots & & & \ddots
\end{pmatrix} \cdot \Delta t
$$

### Solving the System

The deconvolution is:

$$
\mathbf{R} = \frac{1}{CBF} \cdot \mathbf{A}^{-1} \cdot \mathbf{C}
$$

But A⁻¹ amplifies noise, thus regularization is necessary.

## SVD-Based Deconvolution

### Why SVD?

Singular Value Decomposition provides a stable way to invert A:

$$
\mathbf{A} = \mathbf{U} \cdot \mathbf{S} \cdot \mathbf{V}^T
$$

Where S is diagonal with singular values σ₁ > σ₂ > ... > σₙ.

### Truncation for Regularization

Small singular values amplify noise, thus the method truncates them:

$$
\mathbf{A}^{-1}_{truncated} = \mathbf{V} \cdot \mathbf{S}^{-1}_{truncated} \cdot \mathbf{U}^T
$$

Where σᵢ < threshold × σ₁ are set to zero.

## Deconvolution Methods

### sSVD (Standard SVD)

sSVD is a direct SVD of the convolution matrix. It is simple, but it is sensitive to bolus delay. The threshold is typically 0.1-0.2.

### cSVD (Circular SVD)

cSVD uses a block-circulant matrix (it assumes a periodic signal). It is delay-insensitive, but it may underestimate CBF.

### oSVD (Oscillation-Index SVD)

Selects the threshold of each voxel from the oscillation of R(t). It uses the block-circulant matrix. It is adaptive and noise-tolerant, but it is more complex.

The oscillation index of a residue function with N time points is:

$$
OI = \frac{1}{N} \cdot \frac{1}{\max_i |R(t_i)|} \sum_{i=1}^{N-1} \left| R(t_{i+1}) - R(t_i) \right|
$$

osipy tries 20 thresholds from 0.01 to 0.5. For each voxel, it keeps the threshold that gives the lowest OI below the target (`oscillation_index`, default 0.035). If no threshold gives an OI below the target, it uses `default_threshold` (default 0.2).

### Tikhonov

Replaces the truncation with a filter on the singular values of the block-circulant matrix:

$$
\frac{1}{\sigma_i} \rightarrow \frac{\sigma_i}{\sigma_i^2 + \lambda^2}
$$

The regularization parameter `lambda_` (default 0.1) is the same for all voxels.

## Extracting Perfusion Parameters

### From the Residue Function

Once R(t) is estimated:

| Parameter | Calculation |
|-----------|-------------|
| CBF | Maximum of the deconvolved function × scaling factor |
| CBV | Area under C(t) ÷ Area under AIF |
| MTT | Area under the deconvolved function ÷ its maximum (central volume theorem) |
| Tmax | Time to maximum of R(t) |
| TTP | Time to minimum of S(t) |

### CBF Calculation

The deconvolution gives the function $k(t) = CBF \cdot R(t)$ in s⁻¹. Because the maximum of R(t) is 1, the maximum of $k(t)$ is the flow. osipy sets negative values of $k(t)$ to zero and converts the maximum to mL/100g/min:

$$
CBF = \frac{6000}{\rho} \cdot \max_t k(t)
$$

Where ρ is the tissue density (`density`, default 1.04 g/mL) and 6000 converts s⁻¹ to min⁻¹ and mL/g to mL/100g. osipy does not apply the hematocrit factor to CBF.

### CBV Calculation

From conservation of tracer, CBV is the ratio of the areas under the tissue curve and the AIF. osipy computes the two areas from the ΔR2* curves with the trapezoidal rule and gives CBV in mL/100g:

$$
CBV = 100 \cdot \frac{k_H}{\rho} \cdot \frac{\int_0^T C_{tissue}(t) \, dt}{\int_0^T C_{AIF}(t) \, dt}
$$

Where $k_H$ is the ratio of the hematocrit in large and small vessels (`hematocrit_ratio`, default 0.73), ρ is the tissue density and T is the end of the acquisition. `density` and `hematocrit_ratio` are arguments of `compute_perfusion_maps`.

### MTT via Central Volume Theorem

The Central Volume Theorem relates MTT, CBV and CBF:

$$
MTT = \frac{CBV}{CBF}
$$

With deconvolution (the default), osipy computes MTT in seconds as the area under $k(t)$ divided by its maximum:

$$
MTT = \frac{\int_0^T k(t) \, dt}{\max_t k(t)}
$$

With `deconvolve=False`, osipy computes MTT as CBV / CBF.

## Delay and Dispersion

### Bolus Delay

If a delayed artery feeds the tissue, the signal arrives later, and standard deconvolution interprets this as low CBF. Use cSVD or delay-corrected methods.

![Side-by-side comparison of AIF and delayed tissue concentration curves.](../assets/figures/dsc_bolus_delay.png)

### Bolus Dispersion

As blood flows through vessels, the bolus spreads: the peak concentration decreases and the duration increases. This affects CBF estimation.

## Leakage Correction

### The Problem

In tumors with BBB breakdown, contrast leaks into tissue:

1. A T1 effect: the leakage increases the signal (opposite to the T2* effect)
2. A T2* contamination: the concentration curve is altered

### Boxerman-Schmainda-Weisskoff (BSW) Correction

Boxerman et al. (2006) approximate the measured curve of each voxel, $\Delta \tilde{R}_2^*(t)$, as a linear combination of two terms. The first term is the mean curve of the non-enhancing voxels of the whole brain, $\overline{\Delta R_2^*}(t)$. The second term is its time integral:

$$
\Delta \tilde{R}_2^*(t) \approx K_1 \cdot \overline{\Delta R_2^*}(t) - K_2 \int_0^t \overline{\Delta R_2^*}(t') \, dt'
$$

The $K_1$ term is the curve without leakage. The $K_2$ term is the effect of the leakage. A linear least-squares fit gives $K_1$ and $K_2$ for each voxel. The paper corrects the CBV estimate with the $K_2$ term only. Written for the curve, the correction is:

$$
\Delta R^*_{2,\mathrm{corr}}(t) = \Delta \tilde{R}_2^*(t) + K_2 \int_0^t \overline{\Delta R_2^*}(t') \, dt'
$$

!!! warning "The osipy implementation is different from the paper"

    `correct_leakage` with `method="bsw"` fits this model for each voxel:

    $$
    \Delta R_2^*(t) - \Delta R^*_{2,\mathrm{ref}}(t) = K_1 \cdot C_a(t) + K_2 \int_0^t C_a(\tau) \, d\tau
    $$

    Where $C_a$ is the AIF and $\Delta R^*_{2,\mathrm{ref}}$ is the mean curve of the reference tissue. The differences from the paper are:

    - The regressors are the AIF and its integral, not the reference curve and its integral. osipy subtracts the reference curve from the measured curve before the fit.
    - The $K_2$ term has a positive sign.
    - The corrected curve is the measured curve minus the $K_1$ term and the $K_2$ term.
    - The options call $K_1$ the T1 leakage term and $K_2$ the T2* leakage term. In the paper, $K_1$ scales the curve without leakage and $K_2$ is the leakage term.

    Thus the `k1` and `k2` maps of osipy are not the $K_1$ and $K_2$ of the paper. Examine the corrected curves before you use the corrected CBV.

## Practical Considerations

### AIF Selection

An accurate deconvolution depends on the AIF. The AIF should represent the input to the tissue. Avoid partial volume with tissue, and consider the delay to the imaging region.

### Threshold Selection

An SVD truncation threshold that is too high smooths R(t) and underestimates CBF. A threshold that is too low gives a noisy R(t) and unreliable parameters. The typical range is 0.05-0.20 relative to σ₁.

### Normalization

Results may need normalization. rCBV is CBV relative to white matter. The normalization accounts for intersubject AIF variability.

## The Steps of the DSC Pipeline

`DSCPipeline` does these steps in sequence:

1. Convert the signal to ΔR2* (echo time and baseline frames from the acquisition parameters)
2. Get the AIF: from `aif_signal`, from `aif_voxels`, or from the voxels with the highest peak
3. Apply the leakage correction (the method `none` gives no correction)
4. Calculate CBV from the area under the curve
5. Deconvolve, and derive CBF, MTT and the arterial delay

The pipeline has no normalization step. To run it, see [How to Run a Complete Pipeline](../how-to/run-complete-pipeline.md).

## Clinical Applications

### Stroke

Perfusion maps help identify the infarct core (very low CBF and CBV) and the penumbra (low CBF, maintained CBV). A Tmax delay is an indicator of collateral flow.

### Tumors

DSC provides rCBV, which correlates with tumor grade, and leakage, which indicates BBB breakdown. The changes with treatment permit response assessment.

## References

1. Østergaard L et al. "High resolution measurement of cerebral blood flow using intravascular tracer bolus passages." *Magn Reson Med* 1996.

2. Wu O et al. "Tracer arrival timing-insensitive technique for estimating flow in MR perfusion-weighted imaging using singular value decomposition with a block-circulant deconvolution matrix." *Magn Reson Med* 2003.

3. Boxerman JL, Schmainda KM, Weisskoff RM. "Relative cerebral blood volume maps corrected for contrast agent extravasation significantly correlate with glioma tumor grade, whereas uncorrected maps do not." *AJNR Am J Neuroradiol* 2006;27(4):859-867.

## See Also

- [DSC-MRI Tutorial](../tutorials/dsc-analysis.md)
- [How to Use a Custom AIF](../how-to/use-custom-aif.md)
