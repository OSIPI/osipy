# Understanding ASL Physics

Arterial Spin Labeling (ASL) is a non-contrast MRI technique for measuring cerebral blood flow.

## The Core Idea

ASL uses the body's own blood water as an endogenous tracer. By magnetically "labeling" arterial blood before it enters the brain, we create a measurable perfusion signal without injecting any contrast agent.

## The Labeling Process

### Magnetic Labeling

Blood water has a magnetic moment (like a tiny compass). ASL manipulates this:

1. At equilibrium, blood protons align with the magnetic field (M₀)
2. For the labeling, RF pulses flip the magnetization (inversion or saturation)
3. Labeled blood flows into the imaging region
4. The readout measures the difference between labeled and unlabeled images

<figure markdown="span">
![Diagram of the ASL labeling process](../assets/figures/asl_labeling_process.svg)
<figcaption>RF pulses invert the magnetization of the arterial blood at the labeling plane. The labeled blood arrives in the imaging region after the arterial transit time.</figcaption>
</figure>

### Label vs Control

We acquire two types of images. The control image has no labeling (or symmetric "sham" labeling). In the label image, blood is inverted/saturated.

The difference signal (ΔM = Control - Label) is proportional to perfusion.

## Labeling Schemes

### PASL (Pulsed ASL)

Labels a "slab" of blood with a single RF pulse. The labeling efficiency is high (~95-98%). PASL is sensitive to transit time, and the labeled volume is variable. Its parameters are TI (inversion time) and TI₁ (bolus duration, set by QUIPSS II or Q2TIPS saturation).

### CASL (Continuous ASL)

Continuously labels blood at a specific plane. The labeled volume is larger, but there are SAR concerns and magnetization transfer effects. Its parameters are τ (labeling duration) and PLD.

### pCASL (Pseudo-Continuous ASL)

Combines benefits of PASL and CASL using train of RF pulses. The labeling efficiency is high (~80-90%) and the SAR is lower. pCASL is the most widely used scheme in clinical and research settings. Its parameters are τ (labeling duration) and PLD (post-labeling delay).

## The General Kinetic Model

### Single-PLD Equation

For pCASL and CASL, CBF is calculated as:

$$
CBF = \frac{6000 \cdot \lambda \cdot \Delta M \cdot e^{PLD/T_{1b}}}{2 \cdot \alpha \cdot T_{1b} \cdot M_0 \cdot (1 - e^{-\tau/T_{1b}})}
$$

For PASL with a known bolus duration, CBF is calculated as:

$$
CBF = \frac{6000 \cdot \lambda \cdot \Delta M \cdot e^{TI/T_{1b}}}{2 \cdot \alpha \cdot TI_1 \cdot M_0}
$$

For PASL, osipy reads TI from the `pld` parameter and TI₁ from the `bolus_duration` parameter of the acquisition. If `bolus_duration` is not set, osipy uses 700 ms.

Where:

| Symbol | Description | Typical Value |
|--------|-------------|---------------|
| CBF | Cerebral blood flow | mL/100g/min |
| λ | Blood-brain partition coefficient | 0.9 mL/g |
| ΔM | Perfusion-weighted signal | a.u. |
| PLD | Post-labeling delay | 1.5-2.0 s |
| T₁b | T1 of blood | 1.65 s (3T) |
| α | Labeling efficiency | 0.85 (pCASL) |
| τ | Labeling duration | 1.8 s |
| TI | Inversion time (PASL) | from the protocol |
| TI₁ | Bolus duration (PASL) | from the protocol (osipy default: 0.7 s) |
| M₀ | Equilibrium magnetization | from calibration |

## Key Parameters

### Post-Labeling Delay (PLD)

The PLD is the time between labeling and image acquisition. If it is too short, labeled blood has not arrived, and CBF is underestimated. If it is too long, the label has decayed, and the SNR is low. The optimal PLD matches the arterial transit time (~1.5-2.0 s for brain).

<figure markdown="span">
![Timeline of one ASL acquisition](../assets/figures/asl_pld_timeline.svg)
<figcaption>The readout starts one post-labeling delay (PLD) after the end of the labeling.</figcaption>
</figure>

### Labeling Duration (τ)

τ is how long blood is labeled. A longer τ gives more labeled blood and a higher signal. The trade-off is that magnetization transfer effects increase. A typical value is 1.8 s for pCASL.

### Labeling Efficiency (α)

The fraction of blood that is inverted:

| Method | Efficiency |
|--------|------------|
| PASL | 0.95-0.98 |
| CASL | 0.68-0.73 |
| pCASL | 0.80-0.90 |

Measured using: α = 1 - (M_label / M_control)

## M₀ Calibration

### Why M₀ is Needed

The perfusion signal ΔM must be normalized by M₀ for absolute quantification:

$$
CBF \propto \frac{\Delta M}{M_0}
$$

### M₀ Acquisition

Acquire a separate M₀ image with a long TR (> 5 s) for full relaxation, no labeling, and the same coil, geometry and readout as the ASL images. With the same readout, the division by the M₀ image also corrects the differences in transverse relaxation.

### M₀ Corrections

M₀ may need corrections for:

1. T1 recovery, if TR < 5×T1
2. Coil sensitivity (spatial B1 variations)

## Signal-to-Noise Considerations

ASL has inherently low SNR because ΔM is typically 0.5-1.5% of M₀. It needs multiple averages (20-60 pairs typical).

Ways to improve SNR:

- Background suppression
- 3D readout (whole-brain)
- Multiple averages
- Higher field strength (3T > 1.5T)

## Physical Assumptions

### Single-Compartment Model

Standard ASL assumes:

1. A well-mixed single compartment: instantaneous exchange between blood and tissue
2. No venous outflow: all labeled blood remains in imaging volume
3. A uniform arterial transit time (ATT): all blood arrives at same time

These may be violated in:

- Pathology (stroke, tumors)
- White matter (longer ATT)
- Large vessels

### Blood-Brain Barrier

ASL measures flow of water, not contrast agent. Water freely crosses the BBB, and there is no permeability limitation. But the exchange time affects the signal.

## Practical Considerations

### Background Suppression

Background suppression reduces static tissue signal for better ΔM detection. Because T1(tissue) < T1(blood), timed inversion pulses can null the static tissue signal while preserving the labeled blood signal. This improves the quality of the control-label subtraction.

### Motion Sensitivity

ASL is sensitive to motion because the signal is small (ΔM ≈ 1% of M₀) and the subtraction amplifies motion artifacts.

Solutions:

- Background suppression
- 3D acquisition
- Motion correction algorithms

### Partial Volume Effects

At voxel boundaries:

- Gray matter: CBF ≈ 60 mL/100g/min
- White matter: CBF ≈ 25 mL/100g/min
- CSF: CBF = 0

Partial volume correction may be needed for accurate quantification.

## CBF Values

### Expected Ranges

| Tissue | CBF (mL/100g/min) |
|--------|-------------------|
| Gray matter | 50-80 |
| White matter | 20-30 |
| Whole brain average | 40-60 |
| Stroke (acute) | ≈ 0 |
| Tumor (enhancing) | 50-150+ |

### Interpretation

Low CBF occurs with ischemia, infarct and hypoperfusion. High CBF occurs with hyperperfusion, luxury perfusion and tumor. To find an asymmetry, compare the hemispheres.

## Advantages of ASL

ASL is non-invasive: it needs no contrast injection. It needs no IV access, which makes it pediatric-friendly, and it has no nephrotoxicity concerns. It is repeatable (you can acquire multiple times) and quantitative (absolute CBF in mL/100g/min).

## Limitations

ASL has a low SNR and requires multiple averages. It is sensitive to transit time and may miss delayed flow. Coverage was historically 2D, and 3D is now available. Unlike DSC, it gives no timing information (no MTT, Tmax).

## References

1. Alsop DC et al. "Recommended implementation of arterial spin-labeled perfusion MRI for clinical applications: A consensus of the ISMRM Perfusion Study Group and the European Consortium for ASL in Dementia." *Magn Reson Med* 2015;73(1):102-116.

2. Buxton RB et al. "A general kinetic model for quantitative perfusion imaging with arterial spin labeling." *Magn Reson Med* 1998.

3. Dai W et al. "Continuous flow-driven inversion for arterial spin labeling using pulsed radio frequency and gradient fields." *Magn Reson Med* 2008.

## See Also

- [ASL Tutorial](../tutorials/asl-analysis.md)
- [How to Load Perfusion Data](../how-to/load-perfusion-data.md)
