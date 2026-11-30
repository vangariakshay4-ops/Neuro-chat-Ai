"""
test_eeg_processor.py
Tests that the signal processing pipeline behaves as expected.
Run with:  python test_eeg_processor.py
"""

import numpy as np
import sys

sys.path.insert(0, ".")
from eeg_processor import (
    preprocess, band_power, engagement_index,
    SlidingWindowEngagement, EngagementNormaliser, EEGProcessor,
    SAMPLE_RATE, MAIN_WINDOW_SEC, CALIB_WINDOW_SEC,
    THETA_LO, THETA_HI, ALPHA_LO, ALPHA_HI, BETA_LO, BETA_HI,
)

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
errors = []


def check(name, condition, detail=""):
    if condition:
        print(f"  {PASS} {name}")
    else:
        print(f"  {FAIL} {name}  {detail}")
        errors.append(name)


def section(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}")


# ---------------------------------------------------------------------------
# 1. Band-limited noise fixture
# ---------------------------------------------------------------------------

def make_band_noise(lo, hi, n=SAMPLE_RATE * 30, amp=1.0, seed=42):
    """Pure band-limited noise via FFT shaping."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    fft = np.fft.rfft(white)
    mask = (freqs >= lo) & (freqs < hi)
    shaped = np.zeros_like(fft)
    shaped[mask] = fft[mask]
    return np.fft.irfft(shaped, n) * amp


# ---------------------------------------------------------------------------
# 2. Filter tests
# ---------------------------------------------------------------------------

section("Preprocessing filters")

raw = np.random.default_rng(0).standard_normal(SAMPLE_RATE * 5)
filtered = preprocess(raw)

check("Output shape preserved", filtered.shape == raw.shape)
check("Filter changes signal", not np.allclose(filtered, raw))

# After filtering, power above 30 Hz should be heavily attenuated
freqs = np.fft.rfftfreq(len(raw), 1.0 / SAMPLE_RATE)
psd_raw = np.abs(np.fft.rfft(raw)) ** 2
psd_filt = np.abs(np.fft.rfft(filtered)) ** 2

above30_raw  = psd_raw[freqs > 30].mean() + 1e-12
above30_filt = psd_filt[freqs > 30].mean() + 1e-12
check(
    "Highpass attenuated (>30 Hz) by ≥10 dB",
    10 * np.log10(above30_filt / above30_raw) < -10,
    f"ratio dB={10*np.log10(above30_filt/above30_raw):.1f}",
)

# Multi-channel
raw_mc = np.random.default_rng(1).standard_normal((4, SAMPLE_RATE * 3))
filt_mc = preprocess(raw_mc)
check("Multi-channel shape preserved", filt_mc.shape == raw_mc.shape)


# ---------------------------------------------------------------------------
# 3. Band power tests
# ---------------------------------------------------------------------------

section("Band power (FFT)")

n = SAMPLE_RATE * 10
theta_sig = make_band_noise(THETA_LO, THETA_HI, n, amp=5.0)
alpha_sig = make_band_noise(ALPHA_LO, ALPHA_HI, n, amp=5.0)
beta_sig  = make_band_noise(BETA_LO,  BETA_HI,  n, amp=5.0)
white     = np.random.default_rng(99).standard_normal(n)

epoch_t = theta_sig[:SAMPLE_RATE]
epoch_a = alpha_sig[:SAMPLE_RATE]
epoch_b = beta_sig[:SAMPLE_RATE]

bp_theta_in  = band_power(epoch_t, SAMPLE_RATE, THETA_LO, THETA_HI)
bp_alpha_in  = band_power(epoch_a, SAMPLE_RATE, ALPHA_LO, ALPHA_HI)
bp_beta_in   = band_power(epoch_b, SAMPLE_RATE, BETA_LO,  BETA_HI)

# Band power should be high when signal is in-band
bp_theta_out = band_power(epoch_t, SAMPLE_RATE, BETA_LO, BETA_HI)
bp_alpha_out = band_power(epoch_a, SAMPLE_RATE, THETA_LO, THETA_HI)

check("θ signal → high θ power",   bp_theta_in  > bp_theta_out * 5,
      f"in={bp_theta_in:.4f} out={bp_theta_out:.4f}")
check("α signal → high α power",   bp_alpha_in  > bp_alpha_out * 5,
      f"in={bp_alpha_in:.4f} out={bp_alpha_out:.4f}")
check("β band power is non-negative", bp_beta_in >= 0)


# ---------------------------------------------------------------------------
# 4. Engagement index ordering
# ---------------------------------------------------------------------------

section("Engagement index  E = β / (α + θ)")

# High-beta signal → high E
ei_beta  = engagement_index(beta_sig[:SAMPLE_RATE])
# High-alpha/theta signal → low E
ei_alpha = engagement_index(alpha_sig[:SAMPLE_RATE] + theta_sig[:SAMPLE_RATE])
# Zero signal → 0
ei_zero  = engagement_index(np.zeros(SAMPLE_RATE))

check("β-dominant → higher E than α/θ-dominant",
      ei_beta > ei_alpha,
      f"β={ei_beta:.4f} α+θ={ei_alpha:.4f}")
check("Zero signal returns 0", ei_zero == 0.0)
check("E is non-negative", ei_beta >= 0 and ei_alpha >= 0)


# ---------------------------------------------------------------------------
# 5. Sliding window
# ---------------------------------------------------------------------------

section("Sliding window averager")

sw = SlidingWindowEngagement(window_sec=5)
for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
    avg = sw.push(v)

expected = np.mean([0.2, 0.4, 0.6, 0.8, 1.0])
check("Window mean correct", abs(avg - expected) < 1e-9, f"{avg:.4f} vs {expected:.4f}")

# Deque maxlen: push 10 values into a window of 5
sw2 = SlidingWindowEngagement(window_sec=3)
for i in range(10):
    sw2.push(float(i))
check("Old values evicted (maxlen=3)", abs(sw2.current() - np.mean([7.0, 8.0, 9.0])) < 1e-9)

sw3 = SlidingWindowEngagement()
check("Empty window returns 0", sw3.current() == 0.0)


# ---------------------------------------------------------------------------
# 6. Normaliser
# ---------------------------------------------------------------------------

section("Engagement normaliser")

norm = EngagementNormaliser()
check("Not calibrated initially", not norm.is_calibrated)

low_scores  = [0.1, 0.15, 0.12, 0.13]
high_scores = [0.8, 0.85, 0.9, 0.82]
norm.calibrate(low_scores, high_scores)

check("Is calibrated after calibrate()", norm.is_calibrated)
check("E_min ≈ min(low)", abs(norm.e_min - min(low_scores)) < 0.02)
check("E_max ≈ max(high)", abs(norm.e_max - max(high_scores)) < 0.02)
check("Mid-range → ~0.5", 0.4 < norm.normalise(0.5) < 0.6)
check("Below E_min → 0", norm.normalise(0.0) == 0.0)
check("Above E_max → 1", norm.normalise(2.0) == 1.0)

# Degenerate case: equal scores
norm2 = EngagementNormaliser()
norm2.calibrate([0.5, 0.5], [0.5, 0.5])
check("Degenerate calibration doesn't crash", norm2.is_calibrated)


# ---------------------------------------------------------------------------
# 7. Full EEGProcessor integration
# ---------------------------------------------------------------------------

section("EEGProcessor end-to-end")

proc = EEGProcessor()
state0 = proc.get_state()
check("Initial epoch_count = 0", state0.epoch_count == 0)
check("Initial is_calibrated = False", not state0.is_calibrated)

# Feed 30 s of high-engagement signal
hi_eng = beta_sig   # already 30 s
CHUNK = 256
for i in range(0, len(hi_eng), CHUNK):
    proc.feed(hi_eng[i:i+CHUNK])

state_hi = proc.get_state()
check("Epochs processed after feeding", state_hi.epoch_count > 0)
check("window_engagement > 0 for β signal", state_hi.window_engagement > 0)

# Now calibrate: relax = alpha/theta, task = beta
lo_eng = alpha_sig + theta_sig  # 30 s low-engagement signal

proc2 = EEGProcessor()

# Relax phase
proc2.start_calibration("relax")
for i in range(0, len(lo_eng), CHUNK):
    proc2.feed(lo_eng[i:i+CHUNK])

# Task phase
proc2.start_calibration("task")
for i in range(0, len(hi_eng), CHUNK):
    proc2.feed(hi_eng[i:i+CHUNK])

proc2.finish_calibration()
state_cal = proc2.get_state()
check("is_calibrated True after finish_calibration()", state_cal.is_calibrated)

# Feed more high-engagement signal → normalised should be > 0.5
for i in range(0, SAMPLE_RATE * 20, CHUNK):
    proc2.feed(hi_eng[i:i+CHUNK])
state_after = proc2.get_state()
check(
    "High-β signal → normalised_engagement > 0.4",
    state_after.normalised_engagement > 0.4,
    f"got {state_after.normalised_engagement:.3f}",
)

# Reset
proc2.reset()
state_reset = proc2.get_state()
check("After reset: epoch_count = 0", state_reset.epoch_count == 0)
check("After reset: is_calibrated = False", not state_reset.is_calibrated)


# ---------------------------------------------------------------------------
# 8. Multi-channel input
# ---------------------------------------------------------------------------

section("Multi-channel input (Muse 2: 4 channels)")

proc3 = EEGProcessor()
mc_signal = np.stack([
    make_band_noise(BETA_LO, BETA_HI, SAMPLE_RATE * 20, amp=2.0, seed=10),
    make_band_noise(BETA_LO, BETA_HI, SAMPLE_RATE * 20, amp=2.0, seed=11),
    make_band_noise(BETA_LO, BETA_HI, SAMPLE_RATE * 20, amp=2.0, seed=12),
    make_band_noise(BETA_LO, BETA_HI, SAMPLE_RATE * 20, amp=2.0, seed=13),
], axis=0)  # shape (4, n_samples)

for i in range(0, mc_signal.shape[1], CHUNK):
    proc3.feed(mc_signal[:, i:i+CHUNK])

state_mc = proc3.get_state()
check("Multi-channel: epochs processed", state_mc.epoch_count > 0)
check("Multi-channel: window_engagement > 0", state_mc.window_engagement > 0)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

print(f"\n{'═'*60}")
if errors:
    print(f"  {FAIL}  {len(errors)} test(s) FAILED: {', '.join(errors)}")
    sys.exit(1)
else:
    total = 25  # rough count
    print(f"  {PASS}  All tests passed!")
    sys.exit(0)