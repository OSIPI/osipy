# Understanding Pharmacokinetic Models

Pharmacokinetic (PK) models describe how contrast agent distributes through tissue in DCE-MRI. The choice of model affects both the parameters you can estimate and the accuracy of results.

## The Central Problem

When we inject a gadolinium contrast agent, it flows through blood vessels and leaks into tissue. The concentration-time curve in tissue depends on:

1. How fast contrast arrives (arterial input function)
2. How permeable the vessels are (transfer rate)
3. How much space exists for contrast (volume fractions)

PK models describe these relationships mathematically.

## Tissue Compartments

### The Two-Compartment View

Most models divide tissue into two compartments:

<figure markdown="span">
![Diagram of the plasma and EES compartments](../assets/figures/dce_compartments.svg)
<figcaption>The contrast agent arrives in the blood plasma with the arterial input, and exchanges between the plasma and the extravascular extracellular space (EES).</figcaption>
</figure>

| Symbol | Meaning |
|--------|---------|
| Cp(t) | Plasma concentration (from AIF) |
| Ce(t) | EES concentration (what we estimate) |
| Ktrans | Volume transfer constant (plasma → EES) |
| kep | Rate constant (EES → plasma), where kep = Ktrans/ve |
| vp | Plasma volume fraction |
| ve | EES volume fraction |

## Model Equations

### Standard Tofts model

The simplest model assumes negligible plasma volume (vp ≈ 0):

$$
C_t(t) = K^{trans} \int_0^t C_p(\tau) \cdot e^{-k_{ep}(t-\tau)} d\tau
$$

The model has 2 parameters: Ktrans and ve. It assumes that the blood plasma volume is negligible, that the exchange between plasma and EES is fast, and that first-pass effects are small. Use it for tissues with low vascularity or for a simple analysis.

### Extended Tofts model

Adds the plasma contribution:

$$
C_t(t) = v_p \cdot C_p(t) + K^{trans} \int_0^t C_p(\tau) \cdot e^{-k_{ep}(t-\tau)} d\tau
$$

The model has 3 parameters: Ktrans, ve and vp. Compared with the Standard Tofts model, it accounts for the contrast agent in the blood vessels, is more accurate for highly vascular tissues, and describes the first pass better. Use it for tumors, brain tissue and general use.

### Patlak model

Assumes unidirectional transfer (no backflux):

$$
C_t(t) = v_p \cdot C_p(t) + K^{trans} \int_0^t C_p(\tau) d\tau
$$

The model has 2 parameters: Ktrans and vp. It assumes that contrast agent does not return from the EES to the plasma, which is valid when kep is negligible. A graphical analysis is possible. Use it for early enhancement, highly permeable tissues and screening.

### Two-compartment exchange model (2CXM)

The most complete model separates flow and permeability. It has a plasma compartment and an EES compartment that exchange contrast agent in the two directions. In this model and in the 2CUM, $C_a$ is the arterial concentration (the AIF) and $C_p$ is the concentration in the capillary plasma:

$$
v_p \frac{dC_p}{dt} = F_p (C_a - C_p) - PS \, (C_p - C_e), \qquad
v_e \frac{dC_e}{dt} = PS \, (C_p - C_e)
$$

The tissue concentration $C_t = v_p C_p + v_e C_e$ is the convolution of the AIF with a bi-exponential function:

$$
C_t(t) = F_p \left[ A_1 e^{\lambda_1 t} + A_2 e^{\lambda_2 t} \right] \otimes C_a(t)
$$

$$
\lambda_{1,2} = \frac{1}{2} \left[ -(\alpha + k) \mp \sqrt{(\alpha + k)^2 - \frac{4 \, F_p \, PS}{v_p v_e}} \right], \qquad
A_1 = \frac{\lambda_1 + \beta}{\lambda_1 - \lambda_2}, \qquad
A_2 = \frac{\lambda_2 + \beta}{\lambda_2 - \lambda_1}
$$

Where $\alpha = (F_p + PS)/v_p$, $k = PS/v_e$ and $\beta = PS/v_e + PS/v_p$. In these equations, $F_p$ and $PS$ are in mL/min/mL and $t$ is in minutes. osipy takes and returns $F_p$ and $PS$ in mL/min/100mL.

The model has 4 parameters: Fp, PS, ve and vp. It separates flow (Fp) from permeability (PS), is the most physiologically accurate of these models, and can identify flow-limited vs permeability-limited regimes. It needs a high temporal resolution (a frame interval below 2 seconds), a good SNR and sufficient timepoints.

### Two-compartment uptake model (2CUM)

A simplification of 2CXM that assumes unidirectional uptake (no backflux from EES):

$$
C_t(t) = F_p \left[ (1 - E) \, e^{-t/T_p} \otimes C_a(t) + E \int_0^t C_a(\tau) \, d\tau \right]
$$

$$
E = \frac{PS}{F_p + PS}, \qquad T_p = \frac{v_p}{F_p + PS}
$$

The first term is the contrast agent in the plasma. The second term is the contrast agent that the EES takes up. $E$ is the extraction fraction and $T_p$ is the mean transit time of the plasma compartment. The units are those of the 2CXM equations.

The model has 3 parameters: Fp, PS and vp. Like Patlak, it assumes no backflux from EES to plasma, but it has an explicit flow and separates flow from permeability. Like 2CXM, it separates flow from permeability, but it is simpler: it drops ve and assumes unidirectional transfer. With 3 parameters, it is more identifiable than 2CXM with fewer timepoints.

Use it for tissues where contrast accumulates but does not wash out significantly during the acquisition window, or when the 4-parameter 2CXM is poorly identifiable.

## Model Comparison

| Model | Parameters | Assumptions | Complexity |
|-------|------------|-------------|------------|
| Standard Tofts | 2 | vp ≈ 0 | Low |
| Extended Tofts | 3 | Fast exchange | Medium |
| Patlak | 2 | No backflux | Low |
| 2CUM | 3 | Unidirectional uptake | Medium |
| 2CXM | 4 | None | High |

## Mathematical Details

### Convolution Operation

The integral in these models is a convolution of the AIF with an impulse response:

$$
C_t(t) = C_p(t) \otimes h(t)
$$

For Extended Tofts, the impulse response is:

$$
h(t) = K^{trans} \cdot e^{-k_{ep}t} + v_p \cdot \delta(t)
$$

Tofts, Extended Tofts, 2CXM and 2CUM use one convolution method, the recursive exponential convolution (`expconv`). This method integrates the exponential function exactly and interpolates the AIF linearly between the time points. Patlak and the uptake term of 2CUM need only the cumulative integral of the AIF.

### Relationship Between Parameters

The rate constant kep connects Ktrans and ve:

$$
k_{ep} = \frac{K^{trans}}{v_e}
$$

This means:

- High Ktrans + low ve → fast washout
- Low Ktrans + high ve → slow washout
- Ktrans/kep gives ve directly

### Units and Scaling

You give time in seconds. The models convert time to minutes, thus Ktrans is in min⁻¹. ve and vp are fractions from 0 to 1. For the full list of units, see [Unit Conventions](osipi-standards.md#unit-conventions).

## Physiological Interpretation

### What Ktrans Tells You

Ktrans reflects the combined effect of blood flow (F), which delivers the contrast agent, and permeability (PS), the leakiness of the vessels. In the flow-limited regime (high permeability), Ktrans ≈ F. In the permeability-limited regime (low flow), Ktrans ≈ PS.

For tumors, high Ktrans often indicates:

- Angiogenesis (new vessel formation)
- Increased vessel permeability
- Treatment response (may decrease)

### What ve Tells You

ve represents the extravascular, extracellular space. A high ve means more space for contrast accumulation. A low ve means dense tissue with high cellularity (like tumors).

### What vp Tells You

vp represents blood plasma volume. A high vp means highly vascular tissue. A low vp means poorly perfused tissue.

## Model Selection Guidelines

### Start with Extended Tofts

For most applications, Extended Tofts is a good default. Its 3 parameters capture most variance, and it tolerates different tissue types.

### Use Standard Tofts When

- Low vascularity expected
- Simpler interpretation needed
- Limited temporal resolution

### Use Patlak When

- Only early enhancement phase
- Screening large datasets
- Graphical analysis desired

### Use 2CUM When

- Need to separate F from PS but 2CXM is over-parameterized
- Tissue shows unidirectional uptake (no significant washout)
- Moderate temporal resolution (fewer timepoints than 2CXM requires)

### Use 2CXM When

- High temporal resolution available (a frame interval below 2 s)
- Need to separate F from PS with full exchange
- Research applications

## Arterial Delay

The AIF may arrive at different times in different tissue regions. osipy can estimate the arterial delay of each voxel during the fit: `fit_model(..., fit_delay=True)` adds a `delay` map, in seconds.

This works with any model (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM). The delay parameter shifts the AIF in time before convolution with the impulse response function.
For the code, see [AIF Timing Mismatch](../how-to/handle-fitting-failures.md#aif-timing-mismatch).

## Fitting Considerations

### Identifiability

Not all parameters are always identifiable. With a low SNR, the fit may be reliable for only 2 parameters. A short acquisition limits the ability to estimate ve. Without early data, the fit cannot distinguish vp.

### Initial Guesses

osipy computes the start values of each voxel from the data. For example:

- Ktrans (Tofts, Extended Tofts): 0.1 × max(C_t) / max(AIF), limited to the range 0 to 5 min⁻¹.
- vp (Extended Tofts, 2CXM, 2CUM): C_t / AIF at the time of the AIF peak, limited to a range that depends on the model (0.001 to 0.1 for Extended Tofts).
- ve: 0.2.
- Fp and PS: 20 and 8 mL/min/100mL for 2CXM, 15 and 2 mL/min/100mL for 2CUM.

To replace a start value, use the `initial_guess` argument of `fit_model`, for example `initial_guess={"ve": 0.3}`.

### Parameter Bounds

The bounds keep the parameters physiologically plausible:

| Parameter | Lower | Upper | Unit |
|-----------|-------|-------|------|
| Ktrans | 0.0 | 5.0 | min⁻¹ |
| ve | 0.001 | 1.0 | fraction |
| vp | 0.0 | 1.0 | fraction |

These are the defaults of the Extended Tofts model. `model.get_bounds()` gives the bounds of each model.

## References

1. Tofts PS, Kermode AG. "Measurement of the blood-brain barrier permeability and leakage space using dynamic MR imaging." *Magn Reson Med* 1991.

2. Tofts PS et al. "Estimating kinetic parameters from dynamic contrast-enhanced T1-weighted MRI of a diffusable tracer: Standardized quantities and symbols." *J Magn Reson Imaging* 1999.

3. Sourbron SP, Buckley DL. "Classic models for dynamic contrast-enhanced MRI." *NMR Biomed* 2013.

4. Sourbron SP, Buckley DL. "Tracer kinetic modelling in MRI: estimating perfusion and capillary permeability." *Phys Med Biol* 2012;57(2):R1-R33.

## See Also

- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Compare Multiple Models](../how-to/fit-multiple-models.md)
- [How to Choose Population AIF](../how-to/choose-population-aif.md)
