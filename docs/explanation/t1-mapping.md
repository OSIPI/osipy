# T1 Mapping and Flip Angle Correction

DCE-MRI converts signal to contrast agent concentration through the pre-contrast T1, so an error in T1 propagates into every pharmacokinetic parameter. This page explains why the variable flip angle (VFA) method is sensitive to the transmit field, and how DESPOT1-HIFI removes that sensitivity.

To run it, see [How to Map T1 with Flip Angle Correction](../how-to/map-t1-with-despot1-hifi.md).

## Why VFA depends on the flip angle

VFA fits the spoiled gradient echo (SPGR) signal at several flip angles:

$$
S = M_0 \sin\alpha \, \frac{1 - E}{1 - E\cos\alpha}, \qquad E = e^{-TR/T_1}
$$

The equation rearranges into a straight line, which is why osipy's default VFA fit is a closed-form linear regression with no starting guess and no iterations.

The weakness is that $\alpha$ is taken to be the flip angle prescribed at the console. The transmit field (B1+) is not uniform, especially at 3 T and above, so the actual flip angle is $k_{fa}\,\alpha$ with $k_{fa}$ varying across the image. For small flip angles and short TR the estimated T1 is scaled by roughly $k_{fa}^2$: a 10% flip angle error becomes a T1 error of about 20%. SPGR data alone cannot reveal this, because a change in $k_{fa}$ is almost perfectly compensated by a change in T1 and $M_0$.

## What DESPOT1-HIFI adds

DESPOT1-HIFI (Deoni, 2007) adds one or more inversion-recovery-prepared SPGR (IR-SPGR) volumes to the VFA data. After an inversion pulse the magnetization recovers at a rate set by T1 and depends only weakly on the readout flip angle, so the IR-SPGR signal breaks the compensation between $k_{fa}$ and T1. All volumes are then fitted jointly for three parameters: T1, $M_0$ and $k_{fa}$.

| | VFA | DESPOT1-HIFI |
|---|---|---|
| Data | SPGR at several flip angles | The same, plus IR-SPGR |
| Unknowns | T1, $M_0$ | T1, $M_0$, $k_{fa}$ |
| Solver | Linear regression (optional nonlinear refinement) | Iterative Levenberg-Marquardt |
| Flip angle error | Biases T1 | Estimated |
| Acquisition description | Flip angles, TR | Also inversion delay, readout train length, recovery delay, k-space ordering |

The IR-SPGR signal has no linear form, so the joint fit is nonlinear. osipy uses the shared `LevenbergMarquardtFitter` with an analytical Jacobian; the linear VFA estimate provides the starting T1 and $M_0$, and $k_{fa}$ starts at 1.

## The IR-SPGR signal model

An IR-SPGR acquisition repeats a cycle: inversion, a delay, a train of small-flip-angle readout excitations, and a recovery delay. osipy describes that cycle explicitly instead of assuming full recovery between inversions or an instantaneous readout:

- during the readout train the magnetization relaxes towards a driven equilibrium with a shortened apparent relaxation time, both of which depend on the actual flip angle;
- the magnetization at the start of each train is the one that repeats from cycle to cycle;
- the signal is taken at the point in the train where the centre of k-space is read.

The expression is adapted from SEPAL (M. Thrippleton, University of Edinburgh), which attributes the readout-train treatment to Deichmann et al. (2000). It assumes ideal inversion and ideal spoiling. It is not one of the IR-SPGR models listed in OSIPI CAPLEX, and CAPLEX has no entry for DESPOT1-HIFI or for $k_{fa}$; the docstrings state the nearest lexicon entries and where the code departs from them.

One consequence of modelling the train: the inversion delay osipy expects runs to the **first** readout pulse, while CAPLEX and most scanner consoles define inversion time to the centre of k-space. The two agree only for centric ordering.

## Limits of the fit

**Magnitude data and local minima.** The model is fitted to magnitude images. When the magnetization of an IR-SPGR volume is still negative at the centre of k-space, taking the magnitude folds the signal and the cost function can have more than one minimum. Starting from $k_{fa} = 1$, the fit can then settle on a wrong T1 that still passes the quality mask. This is a property of the single-start approach, not of osipy's optimizer: SEPAL returns wrong values for nearly the same voxels on the same data. It was not observed on the test protocols in which the IR-SPGR signal has recovered past zero by the centre of k-space.

**Protocol conditioning.** How well T1 and $k_{fa}$ are separated depends on the protocol. A single IR-SPGR volume with a short inversion delay determines long T1 values poorly, and a protocol with as many volumes as parameters can have several exact solutions. Noise then produces large T1 scatter even though every fit converges.

**No goodness-of-fit cutoff.** The quality mask rejects voxels that were not fitted or whose fit ended on a parameter bound. Like the shared fitter, it does not threshold R²; with three to five volumes for three parameters R² is high even for poor fits. The R² map is returned so that it can be inspected, and a spatially noisy $k_{fa}$ map is often the clearest warning, since B1+ varies smoothly.

**Propagation to concentration.** A B1-corrected T1 has to be used with the same corrected flip angle when the dynamic signal is converted to concentration; combining a corrected T1 with the prescribed flip angle is inconsistent. `DCEPipeline` therefore applies the estimated $k_{fa}$ to the dynamic flip angle. This is valid when the T1 mapping volumes and the dynamic series share a transmit calibration, which a prescan between them can break.

## References

1. Deoni SCL. High-resolution T1 mapping of the brain at 3T with driven equilibrium single pulse observation of T1 with high-speed incorporation of RF field inhomogeneities (DESPOT1-HIFI). J Magn Reson Imaging 2007;26(4):1106-1111. [doi:10.1002/jmri.21130](https://doi.org/10.1002/jmri.21130)
2. SEPAL 1.3.2, <https://github.com/mjt320/SEPAL>
3. Deichmann R et al. Optimization of 3-D MP-RAGE sequences for structural brain imaging. NeuroImage 2000;12(1):112-127. [doi:10.1006/nimg.2000.0601](https://doi.org/10.1006/nimg.2000.0601) (cited by SEPAL for the readout-train treatment)
4. OSIPI CAPLEX, <https://osipi.github.io/OSIPI_CAPLEX/>
