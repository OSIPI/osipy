# Understanding DSC Deconvolution

DSC-MRI uses deconvolution to extract perfusion parameters from the measured signal.

## The Measurement

DSC-MRI tracks a gadolinium bolus through brain tissue using T2*-weighted imaging. The signal drops as contrast passes through:

<figure markdown="span">
![DSC signal-time curve](../assets/figures/dsc_signal_drop.svg)
<figcaption>The signal of a voxel decreases while the gadolinium bolus passes, then returns to the baseline.</figcaption>
</figure>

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

<figure markdown="span">
![Residue function R(t)](../assets/figures/dsc_residue_function.svg)
<figcaption>The residue function R(t) starts at 1 and decreases toward 0. The area below it is the mean transit time (MTT).</figcaption>
</figure>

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
a_{ij} = \begin{cases}
\Delta t \cdot \dfrac{C_{AIF}(t_{i-j-1}) + 4\,C_{AIF}(t_{i-j}) + C_{AIF}(t_{i-j+1})}{6} & 0 \le j \le i \\
0 & \text{otherwise}
\end{cases}
$$

Each element is a weighted average of three AIF samples (Østergaard 1996, Eq. 14). The average models the change of the AIF between two samples. $C_{AIF}$ is 0 outside the acquisition.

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

sSVD is a direct SVD of the convolution matrix A. It is simple, but it is sensitive to bolus delay. If the tissue curve arrives before the AIF, sSVD can overestimate CBF (Wu 2003 reports this at SNR 100). The default threshold is 0.2, the optimum of Wu 2003 for TR 1 s and SNR 20.

### cSVD (Circular SVD)

cSVD uses the block-circulant matrix D of Wu 2003. osipy adds N zeros to the AIF and to the tissue curve, thus D has L = 2N rows and columns:

$$
d_{ij} = \begin{cases} a_{ij} & j \le i \\ a_{L+i-j,\,0} & j > i \end{cases}
$$

The upper-left N × N block of D is A. The other blocks wrap the AIF around. Thus a shift of the tissue curve gives the same shift of the solution, and the CBF does not change. The default threshold is 0.1, the optimum of Wu 2003 for TR 1 s and SNR 20.

### oSVD (Oscillation-Index SVD)

oSVD uses the matrix D and selects the threshold of each voxel from the oscillation of the solution f. The oscillation index of the L-point solution is (Wu 2003, Eq. 6):

$$
OI = \frac{1}{L} \cdot \frac{1}{f_{max}} \sum_{k=2}^{L-1} \left| f(k) - 2 f(k-1) + f(k-2) \right|
$$

osipy tries 40 thresholds from 0.01 to 0.95, from low to high. For each voxel, it uses the first threshold that gives an OI below the target (`oscillation_index`). This is the rule of Wu 2003: the threshold increases until the OI falls below the target. If no threshold gives an OI below the target, osipy uses `default_threshold` (default 0.2). Wu 2003 does not give the grid of thresholds.

The default target is 0.035, the optimum of Wu 2003 for TR 1 s and SNR 20. The optimum changes with TR and SNR. Wu 2003 found these values with simulated curves of 200 s. Because the OI is divided by L, the optimum also changes with the length of the acquisition:

| Acquisition | sSVD threshold | cSVD threshold | oSVD target OI |
|-------------|----------------|----------------|----------------|
| TR 1 s, SNR 100 | 0.04 | 0.05 | 0.065 |
| TR 1 s, SNR 20 | 0.20 | 0.10 | 0.035 |
| TR 1.5 s, SNR 100 | 0.04 | 0.03 | 0.085 |
| TR 1.5 s, SNR 20 | 0.10 | 0.10 | 0.095 |

The OI sum is not circular. Thus a shift of the tissue curve can change the threshold that oSVD selects, and the CBF can change by a small quantity.

### Tikhonov

Replaces the truncation with a filter on the singular values of the Toeplitz (causal) matrix, as sSVD uses:

$$
\frac{1}{\sigma_i} \rightarrow \frac{\sigma_i}{\sigma_i^2 + \lambda^2}
$$

Thus it is the solution of $\min_r \|A r - c\|^2 + \lambda^2 \|r\|^2$ (Calamante et al. 2003). Singular values well above $\lambda$ are kept, and those well below are removed, without a hard cut-off.

The method chooses $\lambda$ for each voxel from the L-curve (Hansen and O'Leary 1993), the curve of $\log \|A r - c\|^2$ against $\log \|r\|^2$ as $\lambda$ changes. The corner of this curve, its point of maximum curvature, balances the residual against the size of the solution. The method searches 400 values of $\lambda$ from $10^{-9}$ to $10$ times the largest singular value, and takes the first corner from the large-$\lambda$ end: at high noise the curve can have a second, sharper bend at small $\lambda$ that gives an unstable solution. A voxel without a corner gets the largest $\lambda$. Because $\lambda$ is chosen from the data, the method has no options.

## Extracting Perfusion Parameters

### From the Residue Function

Once R(t) is estimated:

| Parameter | Calculation |
|-----------|-------------|
| CBF | Maximum of the deconvolved function × scaling factor |
| CBV | Area under C(t) ÷ Area under AIF |
| MTT | Area under the deconvolved function ÷ its maximum |
| Arterial delay | Time of the maximum of the deconvolved function. Negative for the matrix D when the tissue curve arrives before the AIF |
| Tmax | Time to maximum of R(t), equal to the arterial delay |
| TTP | Time to minimum of S(t) |

### CBF Calculation

The deconvolution gives the function $k(t) = CBF \cdot R(t)$ in s⁻¹. Because the maximum of R(t) is 1, the maximum of $k(t)$ is the flow. For the matrix D, osipy uses the maximum of all L points of the solution (Wu 2003). osipy converts the maximum to mL/100g/min:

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

With deconvolution, osipy computes MTT in seconds as the area under $k(t)$ divided by its maximum:

$$
MTT = \frac{\int k(t) \, dt}{\max_t k(t)}
$$

osipy keeps the negative values of $k(t)$ in the area. The noise in the tail of $k(t)$ is positive and negative, thus its area goes to 0, and MTT does not change with the length of the acquisition. For the matrix D, the area of the L-point solution is the ratio of the areas under the tissue curve and the AIF. Thus MTT is CBV / CBF, as in Wu 2003. For sSVD, the truncation changes the area, and the two values can be different.

A negative area gives a negative MTT. This occurs when the tissue curve is below its baseline, for example in a noise voxel. Such a curve also gives a negative CBV. osipy keeps the two values, and `compute_perfusion_maps` removes the voxel from `quality_mask`. With `deconvolve=False`, osipy computes MTT from the CBV and CBF maps.

`DeconvolutionResult.residue_function` is the full solution, with its negative values. For sSVD it has n points. For the matrix D it has L = 2n points: point m is at time m · Δt for m < L/2, and at time −(L − m) · Δt for m ≥ L/2. Thus the maximum that gives CBF is always in the array. R2 compares the data with the forward model of this full solution.

## Delay and Dispersion

### Bolus Delay

If a delayed artery feeds the tissue, the signal arrives later, and standard deconvolution interprets this as low CBF. If the tissue curve arrives before the AIF, sSVD can overestimate CBF. Use cSVD or oSVD.

The arterial delay is the time of the maximum of the solution. For the matrix D, a maximum at a point m ≥ L/2 gives the negative delay −(L − m) · Δt (Wu 2003). A negative delay shows that the tissue curve arrives before the AIF. The delay includes the time from the start of the bolus to the maximum of the regularized residue function. Thus the delay of a tissue curve with no shift is not exactly 0.

<figure markdown="span">
![AIF and delayed tissue concentration curves](../assets/figures/dsc_bolus_delay.svg)
<figcaption>The tissue curve starts 6 s after the arterial input function (AIF).</figcaption>
</figure>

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

`correct_leakage` with `method="bsw"` uses the AIF in place of the whole-brain curve. It subtracts the reference curve from the measured curve, and fits this model for each voxel:

$$
\Delta R_2^*(t) - \Delta R^*_{2,\mathrm{ref}}(t) = K_1 \cdot C_a(t) + K_2 \int_0^t C_a(\tau) \, d\tau
$$

Where $C_a$ is the AIF and $\Delta R^*_{2,\mathrm{ref}}$ is the mean curve of the reference tissue. The corrected curve is the measured curve minus the $K_1$ term and the $K_2$ term. The `k1` and `k2` maps of osipy are the coefficients of this model.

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

1. Østergaard L et al. "High resolution measurement of cerebral blood flow using intravascular tracer bolus passages. Part I: Mathematical approach and statistical analysis." *Magn Reson Med* 1996;36(5):715-725. doi:10.1002/mrm.1910360510

2. Wu O et al. "Tracer arrival timing-insensitive technique for estimating flow in MR perfusion-weighted imaging using singular value decomposition with a block-circulant deconvolution matrix." *Magn Reson Med* 2003;50(1):164-174. doi:10.1002/mrm.10522

3. Boxerman JL, Schmainda KM, Weisskoff RM. "Relative cerebral blood volume maps corrected for contrast agent extravasation significantly correlate with glioma tumor grade, whereas uncorrected maps do not." *AJNR Am J Neuroradiol* 2006;27(4):859-867.

4. Calamante F, Gadian DG, Connelly A. "Quantification of bolus-tracking MRI: improved characterization of the tissue residue function using Tikhonov regularization." *Magn Reson Med* 2003;50(6):1237-1247.

5. Hansen PC, O'Leary DP. "The use of the L-curve in the regularization of discrete ill-posed problems." *SIAM J Sci Comput* 1993;14(6):1487-1503.

## See Also

- [DSC-MRI Tutorial](../tutorials/dsc-analysis.md)
- [How to Use a Custom AIF](../how-to/use-custom-aif.md)
