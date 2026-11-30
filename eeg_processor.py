"""
eeg_processor.py
================
Implements the EEG engagement scoring pipeline from:
  Baradari et al. (2025) "NeuroChat: A Neuroadaptive AI Chatbot
  for Customizing Learning Experiences", CUI '25.

Pipeline (Section 3.2):
  1. Bandpass filter 1–30 Hz  +  60 Hz notch filter
  2. Segment into 1-second epochs (250 ms step → continuous stream)
  3. FFT → band power for θ (4–7 Hz), α (7–11 Hz), β (11–20 Hz)
  4. Engagement Index  E = β / (α + θ)         [Pope et al. 1995]
  5. 15-second sliding window average (main task)
     10-second sliding window average (calibration)
  6. Normalise: E_norm = (E – E_min) / (E_max – E_min)
     where E_min/E_max come from a calibration phase

Muse 2 electrode layout (10-20): Fpz (ref), AF7, AF8, TP9, TP10
Sampling rate: 256 Hz
"""

import numpy as np
from collections import deque
from scipy.signal import butter, sosfilt, iirnotch, sosfiltfilt
from dataclasses import dataclass, field
from typing import Optional
import threading
import time


# ---------------------------------------------------------------------------
# Band definitions (Hz) — exactly as in the paper (Section 3.2.3)
# ---------------------------------------------------------------------------
THETA_LO, THETA_HI = 4.0, 7.0
ALPHA_LO, ALPHA_HI = 7.0, 11.0
BETA_LO,  BETA_HI  = 11.0, 20.0

SAMPLE_RATE = 256          # Muse 2 native sample rate
EPOCH_SAMPLES = SAMPLE_RATE          # 1-second epochs
EPOCH_STEP_MS = 250                  # new epoch every 250 ms
EPOCH_STEP_SAMPLES = int(SAMPLE_RATE * EPOCH_STEP_MS / 1000)  # 64

MAIN_WINDOW_SEC = 15                 # sliding window for main task
CALIB_WINDOW_SEC = 10                # sliding window during calibration

OUTLIER_SIGMA = 3.0                  # remove outliers beyond ±3σ


# ---------------------------------------------------------------------------
# Filter design helpers
# ---------------------------------------------------------------------------

def _make_bandpass(lo: float, hi: float, fs: float, order: int = 4):
    """Butterworth bandpass as second-order sections."""
    nyq = fs / 2.0
    return butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")


def _make_notch(freq: float, fs: float, Q: float = 30.0):
    """IIR notch filter converted to SOS."""
    b, a = iirnotch(freq / (fs / 2.0), Q)
    # Convert ba → sos manually (scipy iirnotch returns ba)
    from scipy.signal import tf2sos
    return tf2sos(b, a)


# Build filters once at import time
_BP_SOS  = _make_bandpass(1.0, 30.0, SAMPLE_RATE)
_NOTCH_SOS = _make_notch(60.0, SAMPLE_RATE)


def preprocess(raw: np.ndarray) -> np.ndarray:
    """
    Apply bandpass (1–30 Hz) and notch (60 Hz) filters to a raw EEG chunk.

    Parameters
    ----------
    raw : np.ndarray  shape (n_samples,) or (n_channels, n_samples)

    Returns
    -------
    filtered : same shape as raw
    """
    if raw.ndim == 1:
        x = sosfiltfilt(_BP_SOS, raw)
        x = sosfiltfilt(_NOTCH_SOS, x)
        return x
    else:
        out = np.zeros_like(raw)
        for ch in range(raw.shape[0]):
            x = sosfiltfilt(_BP_SOS, raw[ch])
            x = sosfiltfilt(_NOTCH_SOS, x)
            out[ch] = x
        return out


# ---------------------------------------------------------------------------
# Band power via FFT  (Section 3.2.2)
# ---------------------------------------------------------------------------

def band_power(epoch: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """
    Compute average power in [lo, hi] Hz for a single-channel epoch
    using FFT (periodogram).

    The paper: "Power spectral density is computed via fast Fourier
    transform (FFT), and band power is extracted for each frequency range."
    """
    n = len(epoch)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(epoch * np.hanning(n))) ** 2) / n
    mask = (freqs >= lo) & (freqs < hi)
    return float(np.mean(psd[mask])) if mask.any() else 0.0


def engagement_index(epoch: np.ndarray, fs: float = SAMPLE_RATE) -> float:
    """
    Compute the engagement index for one 1-second epoch.

    E = β / (α + θ)   [Pope et al. 1995; paper eq. 1]

    If the epoch comes from multiple channels the channels are averaged
    before computing band powers (simple but standard for consumer EEG).
    """
    if epoch.ndim > 1:
        epoch = epoch.mean(axis=0)          # average across channels

    theta = band_power(epoch, fs, THETA_LO, THETA_HI)
    alpha = band_power(epoch, fs, ALPHA_LO, ALPHA_HI)
    beta  = band_power(epoch, fs, BETA_LO,  BETA_HI)

    denom = alpha + theta
    if denom < 1e-12:
        return 0.0
    return beta / denom


# ---------------------------------------------------------------------------
# Sliding-window averager
# ---------------------------------------------------------------------------

class SlidingWindowEngagement:
    """
    Maintains a deque of per-epoch engagement scores and returns a
    windowed average, updated every call to push().

    Parameters
    ----------
    window_sec : int   how many seconds of scores to average
    """

    def __init__(self, window_sec: int = MAIN_WINDOW_SEC):
        self.window_sec = window_sec
        self._scores: deque = deque(maxlen=window_sec)   # 1 score per second

    def push(self, score: float) -> float:
        """Add a new 1-second engagement score; return current window mean."""
        self._scores.append(score)
        return float(np.mean(self._scores))

    def current(self) -> float:
        if not self._scores:
            return 0.0
        return float(np.mean(self._scores))

    def reset(self):
        self._scores.clear()


# ---------------------------------------------------------------------------
# Normalisation  (Section 3.2.3)
# ---------------------------------------------------------------------------

class EngagementNormaliser:
    """
    Stores calibration bounds (E_min, E_max) and normalises raw scores.

    E_norm = (E – E_min) / (E_max – E_min)   [paper eq. 2]

    Calibration phases (paper Section 3.2.3):
      • Relaxation task (2 min)  → E_min
      • Word-association task (2 min) → E_max
    Both use a 10-second sliding window.
    """

    def __init__(self):
        self.e_min: Optional[float] = None
        self.e_max: Optional[float] = None

    def calibrate(self, low_scores: list[float], high_scores: list[float]):
        """
        Set E_min / E_max from two lists of raw engagement scores.
        Outliers beyond ±3σ are removed before taking min/max.
        """
        def _clean(scores):
            arr = np.array(scores, dtype=float)
            if len(arr) < 3:
                return arr
            mu, sigma = arr.mean(), arr.std()
            return arr[np.abs(arr - mu) <= OUTLIER_SIGMA * sigma]

        low_clean  = _clean(low_scores)
        high_clean = _clean(high_scores)

        self.e_min = float(low_clean.min())  if len(low_clean)  else 0.0
        self.e_max = float(high_clean.max()) if len(high_clean) else 1.0

        # Guard against degenerate calibration
        if self.e_max <= self.e_min:
            self.e_max = self.e_min + 1e-6

    def normalise(self, raw: float) -> float:
        """Return E_norm clamped to [0, 1]."""
        if self.e_min is None or self.e_max is None:
            raise RuntimeError("Normaliser not calibrated yet.")
        norm = (raw - self.e_min) / (self.e_max - self.e_min)
        return float(np.clip(norm, 0.0, 1.0))

    @property
    def is_calibrated(self) -> bool:
        return self.e_min is not None and self.e_max is not None


# ---------------------------------------------------------------------------
# High-level streaming processor
# ---------------------------------------------------------------------------

@dataclass
class EEGState:
    """Thread-safe snapshot of the current EEG engagement state."""
    raw_engagement: float = 0.0
    normalised_engagement: float = 0.5
    window_engagement: float = 0.0
    is_calibrated: bool = False
    epoch_count: int = 0
    # Human-readable label derived from normalised score
    attention_label: str = "Medium"
    cognitive_load_label: str = "Medium"

    def label_from_score(self, score: float):
        """Update human-readable labels from a normalised [0,1] score."""
        if score < 0.33:
            self.attention_label = "Low"
            self.cognitive_load_label = "Low"
        elif score < 0.66:
            self.attention_label = "Medium"
            self.cognitive_load_label = "Medium"
        else:
            self.attention_label = "High"
            self.cognitive_load_label = "High"


class EEGProcessor:
    """
    Streaming EEG processor.

    Usage
    -----
    proc = EEGProcessor()
    proc.feed(chunk)          # feed raw samples (n_samples,) or (n_ch, n_samples)
    state = proc.get_state()  # thread-safe snapshot

    For calibration:
        proc.start_calibration("relax")
        # ... feed 2 min of data ...
        proc.start_calibration("task")
        # ... feed 2 min of data ...
        proc.finish_calibration()
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.fs = sample_rate
        self._buffer: list[float] = []      # raw sample accumulator
        self._window = SlidingWindowEngagement(MAIN_WINDOW_SEC)
        self._calib_window = SlidingWindowEngagement(CALIB_WINDOW_SEC)
        self._normaliser = EngagementNormaliser()
        self._state = EEGState()
        self._lock = threading.Lock()

        # Calibration bookkeeping
        self._calib_mode: Optional[str] = None   # "relax" | "task"
        self._relax_scores: list[float] = []
        self._task_scores:  list[float] = []

        # Track how many samples we've consumed
        self._samples_consumed = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def feed(self, chunk: np.ndarray):
        """
        Accept a chunk of raw EEG samples.

        chunk : np.ndarray  shape (n_samples,) or (n_channels, n_samples)
        Channels will be averaged; single-channel is fine.
        """
        # Flatten to single channel mean
        if chunk.ndim > 1:
            chunk_1d = chunk.mean(axis=0)
        else:
            chunk_1d = chunk.astype(float)

        self._buffer.extend(chunk_1d.tolist())
        self._process_buffer()

    def get_state(self) -> EEGState:
        with self._lock:
            import copy
            return copy.copy(self._state)

    def start_calibration(self, phase: str):
        """
        phase: "relax" or "task"
        Clears the calibration window for that phase.
        """
        assert phase in ("relax", "task")
        self._calib_mode = phase
        self._calib_window.reset()
        if phase == "relax":
            self._relax_scores.clear()
        else:
            self._task_scores.clear()

    def finish_calibration(self):
        """Compute E_min / E_max and mark processor as calibrated."""
        self._normaliser.calibrate(self._relax_scores, self._task_scores)
        self._calib_mode = None
        with self._lock:
            self._state.is_calibrated = True

    def reset(self):
        self._buffer.clear()
        self._window.reset()
        self._calib_window.reset()
        self._relax_scores.clear()
        self._task_scores.clear()
        self._calib_mode = None
        self._normaliser = EngagementNormaliser()
        with self._lock:
            self._state = EEGState()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_buffer(self):
        """
        Extract complete 1-second epochs (with 250 ms stride),
        compute engagement index for each, update sliding window.
        """
        while len(self._buffer) >= EPOCH_SAMPLES:
            epoch_raw = np.array(self._buffer[:EPOCH_SAMPLES])
            # Advance buffer by epoch step (not full epoch — overlapping windows)
            del self._buffer[:EPOCH_STEP_SAMPLES]

            # Filter
            epoch_filt = preprocess(epoch_raw)

            # Engagement index for this epoch
            ei = engagement_index(epoch_filt, self.fs)

            # Update sliding windows
            win_score = self._window.push(ei)

            with self._lock:
                self._state.raw_engagement = ei
                self._state.window_engagement = win_score
                self._state.epoch_count += 1

                if self._normaliser.is_calibrated:
                    norm = self._normaliser.normalise(win_score)
                    self._state.normalised_engagement = norm
                    self._state.label_from_score(norm)
                    self._state.is_calibrated = True

            # Calibration data collection
            if self._calib_mode == "relax":
                calib_score = self._calib_window.push(ei)
                self._relax_scores.append(calib_score)
            elif self._calib_mode == "task":
                calib_score = self._calib_window.push(ei)
                self._task_scores.append(calib_score)


# ---------------------------------------------------------------------------
# Convenience: simulate calibration from pre-recorded data
# ---------------------------------------------------------------------------

def calibrate_from_arrays(
    proc: EEGProcessor,
    relax_signal: np.ndarray,
    task_signal: np.ndarray,
    chunk_size: int = 256
):
    """
    Feed two pre-recorded signals (shape: n_samples or n_ch x n_samples)
    into the processor's calibration phases in order.
    """
    proc.start_calibration("relax")
    for i in range(0, relax_signal.shape[-1], chunk_size):
        if relax_signal.ndim > 1:
            proc.feed(relax_signal[:, i:i+chunk_size])
        else:
            proc.feed(relax_signal[i:i+chunk_size])

    proc.start_calibration("task")
    for i in range(0, task_signal.shape[-1], chunk_size):
        if task_signal.ndim > 1:
            proc.feed(task_signal[:, i:i+chunk_size])
        else:
            proc.feed(task_signal[i:i+chunk_size])

    proc.finish_calibration()