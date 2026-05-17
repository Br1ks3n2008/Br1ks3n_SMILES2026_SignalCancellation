# SMILES-2026 Solution Report

## Reproducibility

Run the solution from a clean checkout of this repository:

```bash
python -m pip install numpy scipy
python applicant_solution.py
```

If `python` is not available on the local PATH, use `python3` for both commands.

The entrypoint is `applicant_solution.py`. It loads `challenge.mat`, normalizes the six TX channels, builds the fixed task helpers from `task_and_baseline.py`, runs the baseline and final canceller, then writes `results.json`.

The reported metric of record is:

```text
results.json["yours"]["average_db"] = 13.278390984557099 dB
```

The per-channel reductions in the checked-in `results.json` are:

| Channel | Baseline | Final solution |
|---|---:|---:|
| RX0 | 3.9773 dB | 14.0833 dB |
| RX1 | 4.8634 dB | 13.2357 dB |
| RX2 | 3.4855 dB | 12.1128 dB |
| RX3 | 3.7450 dB | 13.6818 dB |

Small numerical differences are possible across BLAS/LAPACK implementations, but the algorithm is deterministic and does not use random initialization.

## Final Solution

Only `applicant_solution.py` was modified for the scoring method. The fixed task file, dataset, and scoring helpers are left unchanged.

The final approach is a staged interference canceller:

1. **TX-driven nonlinear baseline fit.** The first stage reuses the task helper `fit_tx_prediction`, which fits the official third-order intermodulation terms with lags from `MODEL_LAGS`. This captures the part of the RX corruption that is explainable from TX cross-products.

2. **Rank-1 external interference extraction.** After subtracting the TX model, the residual is filtered into the scoring band and projected onto a single spatial mode across the four RX channels. This matches the task statement: the external source is not TX-driven, but it is spatially coherent.

3. **Whitened spatial projection.** The rank-1 projection is performed after equalizing RX-channel residual powers. This was important because the strongest RX channel can otherwise dominate the eigenvector and leave coherent interference behind in weaker channels.

4. **Regularized inverse bandpass reconstruction.** The coherent band-limited estimate is mapped back into a time-domain component with a regularized inverse of the scoring filter. This allows the removed component to remain aligned with the narrow band used by the metric without creating unstable out-of-band artifacts.

5. **Channel-wise complex gain calibration.** The shared external waveform is scaled per RX channel, with an additional tuned gain vector. This accounts for different amplitude and phase responses of the same external source on each receive channel.

6. **Final TX cleanup.** After coherent-source removal, the official TX model is fitted again to remove TX structure that becomes visible only after the large rank-1 residual is gone.

7. **Wide residual teacher.** The last stage fits a broader set of structured TX terms, including linear terms, conjugate/image terms, self-cubic terms, total-envelope terms, opposite-carrier envelope terms, power-level envelope terms, and the original official intermodulation terms. This removes leftover IQ-imbalance-like and envelope-modulated TX leakage while keeping the removed signal explainable enough to pass the scorer guard.

The concepts that contributed most to the high score were:

- **Matching the task decomposition.** Treating the removed signal as "TX nonlinear component plus rank-1 coherent component" directly follows the validity check, so the algorithm improves the metric without being rejected.
- **Working inside the scoring band.** Most estimation is done after applying the same narrow bandpass used by the metric. This makes the least-squares fits focus on the only energy that affects the score.
- **Spatial coherence.** The biggest gain beyond the baseline came from recognizing that the residual still contains a common waveform across RX channels and removing it as a rank-1 source.
- **Whitening before eigen-analysis.** Equalizing channel powers made the rank-1 estimate more balanced across RX channels and improved the average score instead of optimizing only the loudest channel.
- **Layered residual fitting.** Re-fitting TX terms after external-source removal worked better than trying to solve every component in one pass, because each stage exposed a cleaner residual for the next model.
- **Conservative gain tuning.** The final cleanup gains are deliberately below or near one on several channels. This avoids over-subtraction, which can reduce apparent band power but fail the explainability/residual guard.

## Experiments and Failed Attempts

The following ideas were tried or considered but were not kept as the final method:

- **TX-only cancellation.** The provided nonlinear TX model reaches about 4.02 dB average reduction. It is valid but leaves a strong coherent residual, so it cannot reach the higher score alone.
- **Plain rank-1 projection without whitening.** A direct covariance eigenvector worked, but it tended to follow the highest-power RX channel too strongly. Whitening the channels before estimating the spatial mode gave a more balanced result.
- **Subtracting the rank-1 band estimate directly.** Removing only the filtered band estimate was less stable as a full time-domain correction. The regularized inverse scoring filter gave a cleaner component to subtract while keeping the estimate concentrated in the metric band.
- **Aggressive external-source gains.** Larger coherent subtraction could improve one or two channels locally, but it increased unexplained residual energy and risked failing the scorer's explainability check.
- **A single large TX feature model fitted directly to raw RX.** Expanding the TX basis before removing the coherent external source was less reliable, because the external source is not a TX function and can contaminate the fitted TX coefficients.
- **Overpowered final teacher subtraction.** Letting the wide residual teacher subtract at full strength or with larger gains caused overfitting to residual/noise structure. A gain below one kept the improvement while preserving validity.
- **Pure per-channel optimization.** Optimizing each RX channel independently ignored the shared external source structure. It improved isolated channels but hurt the average and made the removed component less consistent with the rank-1 validity model.
