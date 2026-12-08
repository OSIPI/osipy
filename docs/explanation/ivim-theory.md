# Understanding IVIM Theory

Intravoxel Incoherent Motion (IVIM) imaging separates tissue diffusion from microvascular perfusion using diffusion-weighted MRI.

## The Core Concept

In a single imaging voxel, water molecules move in two different ways:

1. True diffusion: random Brownian motion in tissue
2. Pseudo-diffusion: motion in blood within capillaries

These create distinct signal decay patterns at different b-values.

## The Two-compartment model

### Tissue Compartment

Water molecules undergo true diffusion: random thermal motion, constrained by cell membranes. It is relatively slow (D ≈ 1 × 10⁻³ mm²/s).

### Vascular Compartment

Blood water undergoes pseudo-diffusion: flow through randomly oriented capillaries, which appears like fast diffusion. It is much faster (D* ≈ 10-20 × 10⁻³ mm²/s).

<figure markdown="span">
![Diagram of the two IVIM compartments in a voxel](../assets/figures/ivim_compartments.svg)
<figcaption>Water in tissue diffuses slowly (D). Blood flows through capillaries that have random directions, which looks like fast diffusion (D*).</figcaption>
</figure>

## Signal Model

### Bi-Exponential Equation

The IVIM signal model is:

$$
\frac{S(b)}{S_0} = f \cdot e^{-b \cdot D^*} + (1-f) \cdot e^{-b \cdot D}
$$

Where:

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| S(b) | Signal at b-value | measured |
| S₀ | Signal at b=0 | measured |
| f | Perfusion fraction | 0.05-0.30 |
| D* | Pseudo-diffusion coefficient | 5-100 × 10⁻³ mm²/s |
| D | Tissue diffusion coefficient | 0.5-2.0 × 10⁻³ mm²/s |

### Signal Behavior

At different b-values:

<figure markdown="span">
![IVIM signal against the b-value](../assets/figures/ivim_signal_decay.svg)
<figcaption>The perfusion term changes the signal only at small b-values. At large b-values, the signal follows the diffusion term.</figcaption>
</figure>

## Parameter Interpretation

### Diffusion Coefficient (D)

D reflects true tissue diffusion. It measures water mobility in tissue. Cellularity, viscosity and membrane permeability influence it. Blood flow does not affect it.

Clinically, a low D means high cellularity (tumors) or restricted diffusion (stroke). A high D means low cellularity, necrosis or edema.

### Pseudo-Diffusion Coefficient (D*)

D* reflects microvascular blood flow. It is related to blood velocity and capillary geometry, is much faster than tissue diffusion, and has a large variability (10-100 × 10⁻³ mm²/s).

It is called "pseudo-diffusion" because blood flow in randomly oriented capillaries appears as a diffusion-like signal decay, but the mechanism is flow, not thermal motion.

### Perfusion Fraction (f)

f represents the vascular signal fraction:

$$
f = \frac{V_{blood}}{V_{blood} + V_{tissue}} \cdot \frac{T_{2,blood}}{T_{2,tissue}}
$$

It approximately equals the blood volume fraction, weighted by T2 differences. Typical values are 5-30%, depending on tissue.

## Mathematical Details

### Relationship to Conventional DWI

At high b-values (b > 200 s/mm²), perfusion contribution is negligible:

$$
\frac{S(b)}{S_0} \approx (1-f) \cdot e^{-b \cdot D}
$$

Thus the ADC (apparent diffusion coefficient) at high b ≈ D, but perfusion contaminates the ADC at low b.

### Segmented Fitting

osipy's segmented fit follows the OSIPI TF2.4 reference implementation:

1. Fit D from the high b-values only (b > 200 s/mm²):

   Using b ≥ 200 s/mm², fit with iterative weighted least squares on the log signal:
   $$
   \ln(S/S_0) = -b \cdot D + \ln(1-f)
   $$

2. **Step 2**: Compute f from the intercept

   The intercept of the step 1 line, compared with the measured b=0 signal, gives f.

3. **Step 3**: Fix D and f, fit D*.

   Using all b-values with D and f fixed:
   $$
   S/S_0 = f \cdot e^{-b \cdot D^*} + (1-f) \cdot e^{-b \cdot D}
   $$

The `"segmented"` method of osipy uses the two segments to compute the initial estimates. A log-linear fit of the b-values at or above `b_threshold` gives D and f, and the b-values below `b_threshold` give D*. Then the method fits all parameters to all b-values. The `"full"` method does the same fit from different initial estimates.

### Full Fitting

The full fit estimates all three parameters simultaneously. It is more accurate when SNR is high, requires good initial estimates, and may have convergence issues.

## B-Value Selection

### Optimal Sampling

For reliable IVIM:

| B-value range | Purpose | Recommended values |
|---------------|---------|-------------------|
| 0 | Reference signal | 0 |
| 10-50 | Perfusion sensitivity | 10, 20, 30, 40, 50 |
| 100-200 | Transition region | 100, 150, 200 |
| 300-800 | Pure diffusion | 400, 600, 800 |

The minimum is 4 b-values (but limited reliability). 8-10 b-values are recommended.

### Why Multiple Low B-Values?

The perfusion effect decays rapidly:

- At b = 50: ~60% of perfusion signal remains
- At b = 100: ~37% remains
- At b = 200: ~14% remains

More low b-values give a better D* estimation.

## Physical Constraints

### D* > D Constraint

Physically, D* must be greater than D, because blood flow is faster than tissue diffusion. If D* < D, model assumptions are violated.

osipy does not constrain the fit to D* > D, and the bounds of D and D* overlap. After the fit, osipy swaps D and D* in each voxel where D > D*. It also removes each voxel where the fit gave D* ≤ D from the quality mask.

### Parameter Bounds

These are the default bounds of the `biexponential` model:

| Parameter | Lower | Upper | Unit |
|-----------|-------|-------|------|
| D | 0.1 | 5.0 | 10⁻³ mm²/s |
| D* | 2.0 | 100.0 | 10⁻³ mm²/s |
| f | 0.0 | 0.7 | fraction |
| S0 | 0 | no limit | signal unit |

## Simplified Models

### Mono-Exponential (No IVIM)

Ignores perfusion:

$$
S(b)/S_0 = e^{-b \cdot ADC}
$$

- ADC = D when b is high
- ADC > D when low b-values included (perfusion contamination)

### Simplified IVIM

When D* >> D, can use:

$$
S(b)/S_0 \approx (1-f) \cdot e^{-b \cdot D} + f \cdot \delta(b=0)
$$

Where the perfusion term is essentially a step function.

## Applications

### Oncology

IVIM parameters can indicate tumor cellularity (low D = high cellularity), tumor vascularity (high f = more vessels) and treatment response (changes in D, f).

### Liver

IVIM is particularly useful in the liver because of the dual blood supply (portal + arterial), the high perfusion fraction, and the non-invasive assessment of fibrosis.

### Brain

IVIM is challenging in the brain because f is low (small blood volume) and white matter has very low perfusion. But it is useful for stroke and tumors.

## Limitations

### SNR Requirements

IVIM fitting is noise-sensitive. f and D* have high uncertainty. D is less sensitive to noise (estimated from high b-values only). Multiple averages are required.

### Motion Sensitivity

DWI is motion-sensitive. Breathing affects abdominal IVIM, and cardiac pulsation affects the brain. Motion correction is recommended.

### Model Assumptions

The bi-exponential model assumes:

- Two distinct compartments
- No exchange between compartments
- Mono-exponential decay in each

These may be violated in:

- Pathological tissues
- Tissues with multiple compartments
- Very short or long b-value ranges

## Relationship to Other Techniques

### IVIM vs ASL

Both measure perfusion without contrast:

| Aspect | IVIM | ASL |
|--------|------|-----|
| Measures | f, D* | CBF directly |
| Units | fraction, mm²/s | mL/100g/min |
| Technique | Diffusion-weighted | Spin labeling |
| Best for | Liver, tumors | Brain |

### IVIM vs DCE

| Aspect | IVIM | DCE |
|--------|------|-----|
| Contrast | None | Gadolinium |
| Parameters | D, D*, f | Ktrans, ve, vp |
| Perfusion info | Indirect (f) | Direct |
| Safety | No contrast risk | Contrast concerns |

## References

1. Le Bihan D et al. "Separation of diffusion and perfusion in intravoxel incoherent motion MR imaging." *Radiology* 1988.

2. Koh DM et al. "Intravoxel incoherent motion in body diffusion-weighted MRI: Reality and challenges." *AJR* 2011.

3. Federau C. "Intravoxel incoherent motion MRI as a means to measure in vivo perfusion: A review of the evidence." *NMR Biomed* 2017;30(11):e3780.

## See Also

- [IVIM Tutorial](../tutorials/ivim-analysis.md)
- [How to Handle Fitting Failures](../how-to/handle-fitting-failures.md)
