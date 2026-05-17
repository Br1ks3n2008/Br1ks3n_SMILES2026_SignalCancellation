import json

import numpy as np
from scipy.io import loadmat

from task_and_baseline import (
    BW,
    CENTER,
    MODEL_LAGS,
    baseline,
    build_task_helpers,
    make_bandpass,
    shift_signal,
    shifted_window,
)

INVERSE_REGULARIZATION = 1e-2
CHANNEL_GAIN_SHRINK = 1.00
EXTERNAL_CHANNEL_GAIN = np.array([1.12, 1.20, 1.20, 1.00])
TX_SHADOW_GAIN = 1.00
FINAL_TX_CLEANUP_GAIN = np.array([0.45, 0.90, 0.60, 0.60])
FULL_FIT_CHUNK = 40_000
COHERENT_POWER_FLOOR = 1e-12
COHERENT_WHITEN_EXPONENT = 0.50
WIDE_FIT_RIDGE = 1e-5
WIDE_TEACHER_GAIN = 0.95
TEACHER_MASK_FLOOR = 0.35
TEACHER_MASK_POWER = 0.50

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def _band_matrix(x):
    """Apply the locked scoring bandpass to every RX channel."""
    score_filter = helpers["score_filter"]
    return np.column_stack([score_filter(x[:, ch]) for ch in range(x.shape[1])])


def _rank1_projection(band_matrix):
    """Best rank-1 spatially coherent approximation across RX channels."""
    cov = band_matrix.conj().T @ band_matrix / band_matrix.shape[0]
    _, vecs = np.linalg.eigh(cov)
    shared_waveform = band_matrix @ vecs[:, -1]
    denom = np.vdot(shared_waveform, shared_waveform) + 1e-30

    return np.column_stack(
        [
            (np.vdot(shared_waveform, band_matrix[:, ch]) / denom) * shared_waveform
            for ch in range(band_matrix.shape[1])
        ]
    )


def _whitened_rank1_projection(band_matrix):
    """Estimate one coherent source after equalizing RX-channel residual powers."""
    channel_power = np.mean(np.abs(band_matrix) ** 2, axis=0)
    weights = (channel_power + COHERENT_POWER_FLOOR) ** (-COHERENT_WHITEN_EXPONENT)
    weighted = band_matrix * weights[None, :]
    cov = weighted.conj().T @ weighted / weighted.shape[0]
    _, vecs = np.linalg.eigh(cov)
    shared_waveform = weighted @ vecs[:, -1]
    denom = np.vdot(shared_waveform, shared_waveform) + 1e-30

    return np.column_stack(
        [
            (np.vdot(shared_waveform, band_matrix[:, ch]) / denom) * shared_waveform
            for ch in range(band_matrix.shape[1])
        ]
    )


def _same_convolution_response(kernel, n_samples):
    """FFT response matching scipy.signal.convolve(..., mode='same')."""
    center = (len(kernel) - 1) // 2
    equivalent_kernel = np.zeros(n_samples, dtype=np.complex128)
    equivalent_kernel[(np.arange(len(kernel)) - center) % n_samples] = kernel
    return np.fft.fft(equivalent_kernel)


def _inverse_score_filter(target_band_matrix):
    """Build a time-domain signal whose scored band is close to target_band_matrix."""
    kernel = make_bandpass(CENTER, BW, Fs)
    response = _same_convolution_response(kernel, target_band_matrix.shape[0])
    regularized_inverse = np.conj(response) / (
        np.abs(response) ** 2 + INVERSE_REGULARIZATION
    )
    return np.fft.ifft(
        np.fft.fft(target_band_matrix, axis=0) * regularized_inverse[:, None],
        axis=0,
    )


def _fit_channel_gains(current_band_matrix, external_estimate):
    """Least-squares complex gain per RX channel, preserving one shared waveform."""
    estimate_band_matrix = _band_matrix(external_estimate)
    gains = []

    for ch in range(current_band_matrix.shape[1]):
        estimate = estimate_band_matrix[:, ch]
        gains.append(
            np.vdot(estimate, current_band_matrix[:, ch])
            / (np.vdot(estimate, estimate) + 1e-30)
        )

    return CHANNEL_GAIN_SHRINK * np.asarray(gains)


def _window_design_matrix(terms, start, stop):
    return np.column_stack(
        [
            shifted_window(term, lag, start, stop)
            for term in terms
            for lag in MODEL_LAGS
        ]
    )


def _widely_linear_terms(tx_n):
    """Linear, image, and self-cubic terms for IQ-imbalance-like residuals."""
    score_filter = helpers["score_filter"]
    terms = []
    total_envelope = np.sum(np.abs(tx_n) ** 2, axis=1)
    carrier_a_envelope = np.sum(np.abs(tx_n[:, [0, 2, 4]]) ** 2, axis=1)
    carrier_b_envelope = np.sum(np.abs(tx_n[:, [1, 3, 5]]) ** 2, axis=1)
    high_power_envelope = np.sum(np.abs(tx_n[:, [0, 1]]) ** 2, axis=1)
    medium_power_envelope = np.sum(np.abs(tx_n[:, [2, 3]]) ** 2, axis=1)
    low_power_envelope = np.sum(np.abs(tx_n[:, [4, 5]]) ** 2, axis=1)
    power_level_envelopes = (
        high_power_envelope,
        medium_power_envelope,
        low_power_envelope,
    )

    for ch in range(tx_n.shape[1]):
        x = tx_n[:, ch]
        envelope = np.abs(x) ** 2
        opposite_carrier_envelope = (
            carrier_b_envelope if ch % 2 == 0 else carrier_a_envelope
        )
        terms.append(score_filter(x))
        terms.append(score_filter(x.conj()))
        terms.append(score_filter(x * envelope))
        terms.append(score_filter(x.conj() * envelope))
        terms.append(score_filter(x * total_envelope))
        terms.append(score_filter(x.conj() * total_envelope))
        terms.append(score_filter(x * opposite_carrier_envelope))
        terms.append(score_filter(x.conj() * opposite_carrier_envelope))
        for power_level_envelope in power_level_envelopes:
            terms.append(score_filter(x * power_level_envelope))
            terms.append(score_filter(x.conj() * power_level_envelope))

    return tuple(terms)


def _task_intermod_terms(tx_n):
    """Official third-order cross-products reused inside the residual teacher."""
    score_filter = helpers["score_filter"]
    return (
        score_filter(tx_n[:, 0] ** 2 * tx_n[:, 1].conj()),
        score_filter(tx_n[:, 1] ** 2 * tx_n[:, 0].conj()),
        score_filter(tx_n[:, 0] ** 2 * tx_n[:, 3].conj()),
        score_filter(tx_n[:, 3] ** 2 * tx_n[:, 0].conj()),
        score_filter(tx_n[:, 1] ** 2 * tx_n[:, 2].conj()),
        score_filter(tx_n[:, 2] ** 2 * tx_n[:, 1].conj()),
        score_filter(tx_n[:, 3] ** 2 * tx_n[:, 2].conj()),
        score_filter(tx_n[:, 2] ** 2 * tx_n[:, 3].conj()),
        score_filter(tx_n[:, 0] ** 2 * tx_n[:, 5].conj()),
        score_filter(tx_n[:, 5] ** 2 * tx_n[:, 0].conj()),
    )


def _fit_terms_prediction(terms, target, ridge):
    target_band = _band_matrix(target)
    n_features = len(terms) * len(MODEL_LAGS)
    gram = ridge * np.eye(n_features, dtype=np.complex128)
    rhs = np.zeros((n_features, target.shape[1]), dtype=np.complex128)

    for start in range(0, target.shape[0], FULL_FIT_CHUNK):
        stop = min(target.shape[0], start + FULL_FIT_CHUNK)
        x = _window_design_matrix(terms, start, stop)
        gram += x.conj().T @ x
        rhs += x.conj().T @ target_band[start:stop]

    coefs = np.linalg.solve(gram, rhs).reshape(
        len(terms), len(MODEL_LAGS), target.shape[1]
    )
    pred = np.zeros_like(target)

    for term_idx, term in enumerate(terms):
        for lag_idx, lag in enumerate(MODEL_LAGS):
            pred += shift_signal(term, lag)[:, None] * coefs[term_idx, lag_idx][None, :]

    return pred


def _widely_linear_teacher_prediction(tx_n, target):
    return _fit_terms_prediction(
        _widely_linear_terms(tx_n) + _task_intermod_terms(tx_n),
        target,
        WIDE_FIT_RIDGE,
    )


def _band_power_mask(reference):
    """Time-local confidence mask inspired by time-frequency interference detection."""
    band = _band_matrix(reference)
    power = np.mean(np.abs(band) ** 2, axis=1)
    power /= np.percentile(power, 95) + 1e-30
    mask = TEACHER_MASK_FLOOR + (1.0 - TEACHER_MASK_FLOOR) * np.minimum(
        power, 1.0
    ) ** TEACHER_MASK_POWER
    return mask


def your_canceller(tx_n, rx):
    """TX nonlinear cancellation followed by rank-1 external interferer removal."""
    tx_prediction = helpers["fit_tx_prediction"](rx)
    hybrid_tx_prediction = tx_prediction.copy()
    tx_cleaned = rx - hybrid_tx_prediction

    residual_band = _band_matrix(rx - tx_prediction)
    external_band = _whitened_rank1_projection(residual_band)
    external_estimate = _inverse_score_filter(external_band)
    external_estimate += TX_SHADOW_GAIN * helpers["fit_tx_prediction"](external_estimate)
    channel_gains = _fit_channel_gains(residual_band, external_estimate)

    coherent_cleaned = (
        tx_cleaned
        - external_estimate * (channel_gains * EXTERNAL_CHANNEL_GAIN)[None, :]
    )

    tx_residual = (
        helpers["fit_tx_prediction"](coherent_cleaned)
        * FINAL_TX_CLEANUP_GAIN[None, :]
    )
    cleaned = coherent_cleaned - tx_residual
    wide_residual = _widely_linear_teacher_prediction(tx_n, cleaned)
    return cleaned - WIDE_TEACHER_GAIN * wide_residual

print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)
print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
