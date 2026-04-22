"""
toneburst_generator.py
======================
Generates sinusoidal tone burst signals for evaluating the temporal response
of dynamic range compressors, following the method originally proposed by
Metzler and later adopted by Moore, Till & Wakefield (2016).

Signal structure
----------------
Each tone burst consists of three consecutive segments at different amplitude
levels, followed by a silence gap:

  1. **Pre-burst (low level)**  : Steady-state segment at the reference level
                                  (0 dBu), establishing stable gain reduction
                                  before the transient event.
  2. **Overshoot segment**      : High-level segment (+12 dBu above reference)
                                  designed to engage the compressor and produce
                                  the target gain reduction (–8 dB GR).
  3. **Post-burst (low level)** : Return to reference level; used to measure
                                  release time.
  4. **Silence gap**            : Full silence to ensure complete gain recovery
                                  before the next burst event (≥ 2.5 s).

This structure is repeated ``repeats`` times to form the complete test signal.

Calibration note
----------------
``CALIBRATION_0_DBU_DBFS`` maps the analogue reference level (0 dBu) to a
digital full-scale value (dBFS). This value **must** be determined by
calibrating your specific audio interface. The default (–18 dBFS) follows
the EBU R 68 alignment standard and guarantees 18 dB of digital headroom
before clipping, accommodating the +12 dBu overshoot at –6 dBFS.

References
----------
* Metzler, B. (1993). *Audio Measurement Handbook*. Audio Precision.
* Moore, B.C.J., Till, J.A., & Wakefield, G.H. (2016). Loudness and Pitch
  of Tonal Compressor Artefacts. *J. Audio Eng. Soc.*

Command-line usage
------------------
::

    python toneburst_generator.py --freq 1000 --freq 125 --outdir tonebursts
    python toneburst_generator.py --freq 1000 --cal_dbfs -18 --plot
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import soundfile as sf


# ---------------------------------------------------------------------------
# Calibration and signal constants
# ---------------------------------------------------------------------------

#: Maps 0 dBu (analogue reference) to dBFS (digital full scale).
#: Default follows EBU R 68: 0 dBu = –18 dBFS, giving 18 dB of headroom.
#: Adjust this value to match your audio interface calibration.
CALIBRATION_0_DBU_DBFS: float = -18.0

#: Amplitude difference between the overshoot segment and the reference level.
#: +12 dBu above the reference is required to produce –8 dB of gain reduction
#: on a correctly calibrated 1176-type compressor.
OVERSHOOT_DELTA_DB: float = 12.0

#: Default output sample rate in Hz (96 kHz preserves transient accuracy).
DEFAULT_SAMPLE_RATE: int = 96_000

#: Default bit depth for the output WAV file.
DEFAULT_BIT_DEPTH: int = 24

#: Duration in seconds of the pre-burst low-level segment.
DEFAULT_DUR_LOW_BEFORE_S: float = 4.0

#: Duration in seconds of the overshoot (high-level) segment.
DEFAULT_DUR_OVERSHOOT_S: float = 4.0

#: Duration in seconds of the post-burst low-level segment.
DEFAULT_DUR_LOW_AFTER_S: float = 4.0

#: Duration in seconds of the silence gap between bursts.
DEFAULT_SILENCE_S: float = 2.5

#: Number of burst repetitions in the output file.
DEFAULT_REPEATS: int = 10

#: Duration in milliseconds of the optional fade-in / fade-out cosine window.
DEFAULT_FADE_MS: float = 1.0

#: Subtype string passed to ``soundfile.write`` for 24-bit PCM files.
_SF_SUBTYPE_24BIT: str = "PCM_24"


# ---------------------------------------------------------------------------
# Level conversion utilities
# ---------------------------------------------------------------------------

def db_to_amp(db: float) -> float:
    """Convert a dBFS level to a linear peak amplitude.

    Parameters
    ----------
    db : float
        Level in dBFS. Values below –150 dBFS are treated as silence.

    Returns
    -------
    float
        Linear amplitude ∈ [0, ∞).
    """
    if db < -150.0:
        return 0.0
    return 10.0 ** (db / 20.0)


def amp_to_db(amp: float) -> float:
    """Convert a linear peak amplitude to dBFS.

    Parameters
    ----------
    amp : float
        Linear amplitude. Values ≤ 1 × 10⁻⁹ are treated as silence.

    Returns
    -------
    float
        Level in dBFS.
    """
    if amp <= 1e-9:
        return -150.0
    return 20.0 * np.log10(amp)


# ---------------------------------------------------------------------------
# Signal generation primitives
# ---------------------------------------------------------------------------

def _make_sine(
    freq: float,
    duration_s: float,
    sample_rate: int,
    phase: float = 0.0,
) -> np.ndarray:
    """Generate a single-frequency sine wave segment.

    Parameters
    ----------
    freq : float
        Frequency in Hz.
    duration_s : float
        Duration of the segment in seconds.
    sample_rate : int
        Sample rate in Hz.
    phase : float, optional
        Initial phase offset in radians (default 0).

    Returns
    -------
    np.ndarray
        Normalised sine wave with peak amplitude 1.0, dtype float64.
    """
    n_samples = int(np.round(duration_s * sample_rate))
    t = np.arange(n_samples) / sample_rate
    return np.sin(2.0 * np.pi * freq * t + phase)


def _apply_cosine_fade(
    segment: np.ndarray,
    sample_rate: int,
    fade_ms: float,
) -> np.ndarray:
    """Apply a raised-cosine (Hann) fade-in and fade-out to a segment.

    Using a cosine window avoids discontinuities at segment boundaries,
    which would otherwise introduce broadband spectral artefacts.

    Parameters
    ----------
    segment : np.ndarray
        Audio segment to process (modified copy is returned).
    sample_rate : int
        Sample rate in Hz.
    fade_ms : float
        Duration of each fade ramp in milliseconds.

    Returns
    -------
    np.ndarray
        Segment with fades applied.
    """
    n_fade = int(np.round((fade_ms / 1_000.0) * sample_rate))
    if n_fade <= 0 or len(segment) < 2 * n_fade:
        return segment

    segment = segment.copy()
    # Raised-cosine ramp: w[n] = 0.5 · (1 − cos(π·n / N))
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fade) / n_fade))
    segment[:n_fade]  *= ramp
    segment[-n_fade:] *= ramp[::-1]
    return segment


# ---------------------------------------------------------------------------
# Burst configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class ToneBurstConfig:
    """Configuration parameters for tone burst generation.

    Attributes
    ----------
    freq : float
        Carrier frequency in Hz (e.g., 1000.0 or 125.0).
    sample_rate : int
        Output sample rate in Hz.
    calibration_dbfs : float
        dBFS value that corresponds to 0 dBu at the analogue reference point.
        This value is interface-specific and must be measured by calibration.
    overshoot_delta_db : float
        Amplitude increment (in dB) of the overshoot segment above the
        reference level. Must be positive.
    dur_low_before_s : float
        Duration (s) of the pre-burst low-level segment.
    dur_overshoot_s : float
        Duration (s) of the overshoot segment.
    dur_low_after_s : float
        Duration (s) of the post-burst low-level segment.
    silence_s : float
        Duration (s) of the silence gap between consecutive bursts.
    repeats : int
        Number of burst repetitions in the output file.
    apply_fades : bool
        If True, applies a cosine fade to each segment boundary.
    fade_ms : float
        Duration of each fade ramp in milliseconds (only used if
        ``apply_fades`` is True).
    outpath : str | Path
        Output file path for the generated WAV file.
    """
    freq:               float = 1_000.0
    sample_rate:        int   = DEFAULT_SAMPLE_RATE
    calibration_dbfs:   float = CALIBRATION_0_DBU_DBFS
    overshoot_delta_db: float = OVERSHOOT_DELTA_DB
    dur_low_before_s:   float = DEFAULT_DUR_LOW_BEFORE_S
    dur_overshoot_s:    float = DEFAULT_DUR_OVERSHOOT_S
    dur_low_after_s:    float = DEFAULT_DUR_LOW_AFTER_S
    silence_s:          float = DEFAULT_SILENCE_S
    repeats:            int   = DEFAULT_REPEATS
    apply_fades:        bool  = False
    fade_ms:            float = DEFAULT_FADE_MS
    outpath:            Path  = field(default_factory=lambda: Path("toneburst.wav"))

    def __post_init__(self) -> None:
        self.outpath = Path(self.outpath)

    @property
    def level_ref_dbfs(self) -> float:
        """dBFS level of the reference (0 dBu) segment."""
        return self.calibration_dbfs

    @property
    def level_overshoot_dbfs(self) -> float:
        """dBFS level of the overshoot (+12 dBu) segment."""
        return self.calibration_dbfs + self.overshoot_delta_db

    @property
    def will_clip(self) -> bool:
        """True if the overshoot level exceeds 0 dBFS."""
        return self.level_overshoot_dbfs > 0.0

    @property
    def burst_duration_s(self) -> float:
        """Total duration of one burst cycle (active + silence) in seconds."""
        return self.dur_low_before_s + self.dur_overshoot_s + self.dur_low_after_s + self.silence_s

    def print_summary(self) -> None:
        """Print a formatted summary of the configuration to stdout."""
        print("\n" + "=" * 54)
        print("  TONE BURST CONFIGURATION")
        print("=" * 54)
        print(f"  Frequency            : {self.freq:.1f} Hz")
        print(f"  Sample rate          : {self.sample_rate:,} Hz")
        print(f"  Bit depth            : {DEFAULT_BIT_DEPTH} bit")
        print(f"  Calibration          : 0 dBu = {self.calibration_dbfs:.1f} dBFS")
        print(f"  Reference level      : {self.level_ref_dbfs:.1f} dBFS  (0 dBu)")
        print(f"  Overshoot level      : {self.level_overshoot_dbfs:.1f} dBFS "
              f"(+{self.overshoot_delta_db:.0f} dBu)")
        if self.will_clip:
            print(f"  ⚠  Clipping          : YES — overshoot exceeds 0 dBFS")
        print(f"  Segment durations    : {self.dur_low_before_s:.1f}s + "
              f"{self.dur_overshoot_s:.1f}s + {self.dur_low_after_s:.1f}s "
              f"+ {self.silence_s:.1f}s silence")
        print(f"  Repetitions          : {self.repeats}")
        print(f"  Total duration       : {self.burst_duration_s * self.repeats:.1f} s")
        print(f"  Cosine fades         : {'yes (' + str(self.fade_ms) + ' ms)' if self.apply_fades else 'no'}")
        print(f"  Output path          : {self.outpath}")
        print("=" * 54 + "\n")


# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------

def generate_toneburst(config: ToneBurstConfig) -> Path:
    """Generate a tone burst WAV file according to *config*.

    The function constructs one burst cycle, tiles it ``config.repeats`` times,
    optionally clips the result to ±1.0, and writes it to disk as a 24-bit
    PCM WAV file.

    Parameters
    ----------
    config : ToneBurstConfig
        Full specification of the burst signal (levels, durations, paths).

    Returns
    -------
    Path
        Absolute path to the written WAV file.

    Raises
    ------
    ValueError
        If ``config.overshoot_delta_db`` is not positive.
    OSError
        If the output directory cannot be created or the file cannot be
        written.

    Notes
    -----
    When ``config.will_clip`` is True the signal is hard-clipped to ±1.0
    (``numpy.clip``). This accurately reproduces the digital saturation that
    would occur if such a signal were recorded through an analogue interface
    at that calibration level, which is the intended behaviour for testing
    purposes.
    """
    if config.overshoot_delta_db <= 0.0:
        raise ValueError(
            f"overshoot_delta_db must be positive; got {config.overshoot_delta_db}."
        )

    config.print_summary()

    # ------------------------------------------------------------------
    # 1. Compute linear amplitudes
    # ------------------------------------------------------------------
    amp_ref       = db_to_amp(config.level_ref_dbfs)
    amp_overshoot = db_to_amp(config.level_overshoot_dbfs)

    # ------------------------------------------------------------------
    # 2. Build individual segments
    # ------------------------------------------------------------------
    seg_pre      = _make_sine(config.freq, config.dur_low_before_s, config.sample_rate) * amp_ref
    seg_over     = _make_sine(config.freq, config.dur_overshoot_s,  config.sample_rate) * amp_overshoot
    seg_post     = _make_sine(config.freq, config.dur_low_after_s,  config.sample_rate) * amp_ref
    seg_silence  = np.zeros(int(np.round(config.silence_s * config.sample_rate)), dtype=np.float64)

    if config.apply_fades:
        seg_pre  = _apply_cosine_fade(seg_pre,  config.sample_rate, config.fade_ms)
        seg_over = _apply_cosine_fade(seg_over, config.sample_rate, config.fade_ms)
        seg_post = _apply_cosine_fade(seg_post, config.sample_rate, config.fade_ms)

    # ------------------------------------------------------------------
    # 3. Assemble one burst cycle, then tile
    # ------------------------------------------------------------------
    burst  = np.concatenate([seg_pre, seg_over, seg_post, seg_silence])
    signal = np.tile(burst, config.repeats)

    # ------------------------------------------------------------------
    # 4. Clipping check and hard clip
    # ------------------------------------------------------------------
    peak_linear = float(np.max(np.abs(signal)))
    peak_dbfs   = amp_to_db(peak_linear)

    if peak_linear > 1.0:
        excess_db = amp_to_db(peak_linear)
        print(f"  ⚠  Clipping applied: peak was {excess_db:+.2f} dBFS → hard-clipped to 0.0 dBFS.")
        signal = np.clip(signal, -1.0, 1.0)
        peak_linear = 1.0
        peak_dbfs   = 0.0

    # ------------------------------------------------------------------
    # 5. Write to disk
    # ------------------------------------------------------------------
    config.outpath.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(config.outpath), signal.astype(np.float32), config.sample_rate, subtype=_SF_SUBTYPE_24BIT)

    print(f"  ✓  File written  : {config.outpath.resolve()}")
    print(f"     Peak level    : {peak_dbfs:.2f} dBFS\n")

    return config.outpath.resolve()


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_burst_envelope(
    config: ToneBurstConfig,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot the amplitude envelope of a single tone burst cycle.

    Draws filled positive and negative envelope blocks — analogous to the
    tone burst diagrams in Moore et al. (2016) — to clearly show the
    three-segment level structure without plotting individual oscillation
    cycles (which are unresolvable at this time scale).

    Parameters
    ----------
    config : ToneBurstConfig
        Configuration used to compute envelope shape and level markers.
    ax : plt.Axes, optional
        Existing Matplotlib axes to draw into. If None, a new figure is
        created.

    Returns
    -------
    ax : plt.Axes
    """
    sr   = config.sample_rate
    a_ref = db_to_amp(config.level_ref_dbfs)
    a_ovr = db_to_amp(min(config.level_overshoot_dbfs, 0.0))  # cap at 0 dBFS for display

    # Build envelope array for one burst cycle
    n_total   = int(np.round(config.burst_duration_s * sr))
    envelope  = np.zeros(n_total)
    time_axis = np.arange(n_total) / sr

    i0 = 0
    i1 = int(np.round(config.dur_low_before_s * sr))
    i2 = i1 + int(np.round(config.dur_overshoot_s * sr))
    i3 = i2 + int(np.round(config.dur_low_after_s * sr))

    envelope[i0:i1] = a_ref
    envelope[i1:i2] = a_ovr
    envelope[i2:i3] = a_ref
    # silence: already zero

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    ax.fill_between(time_axis,  envelope, -envelope, color="black", alpha=0.88)
    ax.plot(time_axis,  envelope, color="black", linewidth=2.0)
    ax.plot(time_axis, -envelope, color="black", linewidth=2.0)

    # Reference level lines
    ax.axhline( a_ref, color="seagreen",   linestyle="--", linewidth=1.2,
                label=f"Reference  {config.level_ref_dbfs:.1f} dBFS  (0 dBu)")
    ax.axhline(-a_ref, color="seagreen",   linestyle="--", linewidth=1.2)
    ax.axhline( a_ovr, color="darkorange", linestyle="--", linewidth=1.2,
                label=f"Overshoot  {config.level_overshoot_dbfs:.1f} dBFS  (+{config.overshoot_delta_db:.0f} dBu)"
                       + ("  [clipped]" if config.will_clip else ""))
    ax.axhline(-a_ovr, color="darkorange", linestyle="--", linewidth=1.2)

    # Segment boundary markers
    for x, lbl in [
        (config.dur_low_before_s,                                          "Overshoot start"),
        (config.dur_low_before_s + config.dur_overshoot_s,                 "Overshoot end"),
        (config.dur_low_before_s + config.dur_overshoot_s + config.dur_low_after_s, "Silence start"),
    ]:
        ax.axvline(x, color="crimson", linestyle=":", linewidth=1.2, alpha=0.75, label=lbl)

    title = (
        f"Tone Burst Envelope — {config.freq:.0f} Hz | "
        f"0 dBu = {config.calibration_dbfs:.1f} dBFS"
    )
    if config.will_clip:
        title += "  ⚠ CLIPPING"

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Linear Amplitude", fontsize=10)
    ax.set_ylim(-1.10, 1.10)
    ax.set_xlim(0.0, config.burst_duration_s)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
    ax.grid(True, alpha=0.35, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, framealpha=0.9, loc="upper right")
    return ax


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toneburst_generator",
        description=(
            "Generate sinusoidal tone burst signals for compressor temporal "
            "response evaluation (Metzler / Moore et al., 2016)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--freq", type=float, nargs="+", default=[1000.0, 125.0], metavar="HZ",
        help="One or more carrier frequencies in Hz.",
    )
    parser.add_argument(
        "--sr", type=int, default=DEFAULT_SAMPLE_RATE, metavar="HZ",
        help="Output sample rate in Hz.",
    )
    parser.add_argument(
        "--cal_dbfs", type=float, default=CALIBRATION_0_DBU_DBFS, metavar="DBFS",
        help="dBFS value corresponding to 0 dBu at the analogue reference point.",
    )
    parser.add_argument(
        "--overshoot_db", type=float, default=OVERSHOOT_DELTA_DB, metavar="DB",
        help="Amplitude increment (dB) of the overshoot segment above the reference.",
    )
    parser.add_argument(
        "--repeats", type=int, default=DEFAULT_REPEATS, metavar="N",
        help="Number of burst repetitions per output file.",
    )
    parser.add_argument(
        "--silence", type=float, default=DEFAULT_SILENCE_S, metavar="S",
        help="Silence gap duration between bursts in seconds.",
    )
    parser.add_argument(
        "--fades", action="store_true",
        help="Apply cosine fades at segment boundaries.",
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path("tonebursts"), metavar="DIR",
        help="Output directory for generated WAV files.",
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Display the burst envelope plot before writing (first frequency only).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for command-line execution."""
    parser = _build_arg_parser()
    args   = parser.parse_args(argv)

    for i, freq in enumerate(args.freq):
        fname = f"toneburst_{int(freq)}Hz.wav"
        cfg = ToneBurstConfig(
            freq               = freq,
            sample_rate        = args.sr,
            calibration_dbfs   = args.cal_dbfs,
            overshoot_delta_db = args.overshoot_db,
            repeats            = args.repeats,
            silence_s          = args.silence,
            apply_fades        = args.fades,
            outpath            = args.outdir / fname,
        )
        if args.plot and i == 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            plot_burst_envelope(cfg, ax=ax)
            fig.tight_layout()
            plt.show()

        generate_toneburst(cfg)


# ---------------------------------------------------------------------------
# Direct execution (script mode)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Edit the configurations below to match your calibration and target
    # compressor settings, then run:  python toneburst_generator.py
    # -----------------------------------------------------------------------

    OUTPUT_DIR = Path("tonebursts")

    # -- Standard configuration: EBU R 68 alignment (0 dBu = –18 dBFS) --
    # Overshoot at +12 dBu → –6 dBFS: no clipping, 6 dB digital headroom.
    configs_standard = [
        ToneBurstConfig(
            freq             = 1000.0,
            calibration_dbfs = -18.0,
            outpath          = OUTPUT_DIR / "toneburst_1kHz_EBU_R68.wav",
        ),
        ToneBurstConfig(
            freq             = 125.0,
            calibration_dbfs = -18.0,
            outpath          = OUTPUT_DIR / "toneburst_125Hz_EBU_R68.wav",
        ),
    ]

    # -- Alternative: –6 dBFS calibration (overshoot clips; test-only use) --
    # configs_clipped = [
    #     ToneBurstConfig(
    #         freq             = 1_000.0,
    #         calibration_dbfs = -6.0,
    #         outpath          = OUTPUT_DIR / "toneburst_1kHz_CLIPPED.wav",
    #     ),
    # ]

    # Generate and plot the first file; write all silently afterwards.
    for i, cfg in enumerate(configs_standard):
        if i == 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            plot_burst_envelope(cfg, ax=ax)
            fig.tight_layout()
            plt.show()
        generate_toneburst(cfg)

    sys.exit(0)