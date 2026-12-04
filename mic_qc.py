"""Guided acoustic and audio quality tests for the HK-ARRAYMIC-V3.2-4."""
from __future__ import annotations

import json
import csv
import math
import re
import shutil
import signal
import subprocess
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

TEST_ID = "MIC-007"
SAMPLE_RATE = 48_000
CHANNELS = 2
CAPTURE_SECONDS = 10
SNR_PASS_DB = 55.0
SNR_TARGET_LOW_DB = 61.0
SNR_TARGET_HIGH_DB = 63.0
SNR_VENDOR_DB = 64.0
SENSITIVITY_ID = "MIC-004"
SENSITIVITY_REPEATS = 3
SENSITIVITY_REFERENCE_DBFS_PA = -26.0
SENSITIVITY_TOLERANCE_DB = 3.0
FREQUENCY_ID = "MIC-005"
FREQUENCY_MIN_HZ = 100.0
FREQUENCY_MAX_HZ = 16_000.0
FREQUENCY_REPEATS = 3
FREQUENCY_CAPTURE_SECONDS = 10
CHIRP_SECONDS = 8
FREQUENCY_STRICT_BAND = (300.0, 8_000.0)
FREQUENCY_STRICT_TOLERANCE_DB = 3.0
FREQUENCY_WIDE_DROP_DB = 6.0
THD_ID = "MIC-008"
THD_LEVELS = (94, 104, 114)
THD_LIMIT_PERCENT = {94: 1.0, 104: 3.0, 114: None}
THD_HARMONIC_COUNT = 10
SELF_NOISE_ID = "MIC-006"
SELF_NOISE_REPEATS = 3
SELF_NOISE_CAPTURE_SECONDS = 60
SELF_NOISE_AMBIENT_LIMIT_DBA = 20.0
SELF_NOISE_SNR_LIMIT_DBA = 55.0
SELF_NOISE_REFERENCE_SPL_DB = 94.0


def list_capture_sources() -> tuple[list[str], str]:
    result = subprocess.run(["pactl", "list", "short", "sources"], check=True, capture_output=True, text=True, timeout=5)
    sources = [line.split("\t")[1] for line in result.stdout.splitlines() if len(line.split("\t")) > 1 and not line.split("\t")[1].endswith(".monitor")]
    default = subprocess.run(["pactl", "get-default-source"], check=True, capture_output=True, text=True, timeout=5).stdout.strip()
    return sources, default


def list_playback_sinks() -> tuple[list[str], str]:
    result = subprocess.run(["pactl", "list", "short", "sinks"], check=True, capture_output=True, text=True, timeout=5)
    sinks = [line.split("\t")[1] for line in result.stdout.splitlines() if len(line.split("\t")) > 1]
    default = subprocess.run(["pactl", "get-default-sink"], check=True, capture_output=True, text=True, timeout=5).stdout.strip()
    return sinks, default


def read_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("Tệp thu không phải PCM 16-bit.")
        channels = wav.getnchannels()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    values = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if channels < 1 or values.size % channels:
        raise ValueError("Số kênh hoặc kích thước dữ liệu WAV không hợp lệ.")
    return values.reshape(-1, channels), rate


def a_weighted_rms(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return per-channel RMS after A weighting, using the same FFT weighting for each clip."""
    weighted = a_weighted_samples(samples, sample_rate)
    return np.sqrt(np.mean(weighted * weighted, axis=0))


def a_weighted_samples(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return zero-phase A-weighted samples using the app's FFT weighting curve."""
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("Không có mẫu âm thanh để phân tích.")
    x = samples - np.mean(samples, axis=0, keepdims=True)
    frequencies = np.fft.rfftfreq(x.shape[0], d=1.0 / sample_rate)
    f2 = frequencies * frequencies
    f4 = f2 * f2
    numerator = (12194.0 ** 2) * f4
    denominator = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
    response = np.zeros_like(frequencies)
    valid = frequencies > 0
    response[valid] = numerator[valid] / np.maximum(denominator[valid], 1e-30)
    response_db = 20.0 * np.log10(np.maximum(response, 1e-30)) + 2.0
    weights = np.where(valid, 10.0 ** (response_db / 20.0), 0.0)
    spectrum = np.fft.rfft(x, axis=0)
    weighted = np.fft.irfft(spectrum * weights[:, None], n=x.shape[0], axis=0)
    return weighted


def a_weighted_rms_chunked(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """A-weight long captures in overlapping chunks to limit peak memory."""
    chunk_size = 6 * sample_rate
    hop_size = 5 * sample_rate
    power_sum = np.zeros(samples.shape[1], dtype=np.float64)
    sample_sum = 0
    for start in range(0, samples.shape[0], hop_size):
        chunk = samples[start:min(start + chunk_size, samples.shape[0])]
        if chunk.shape[0] <= sample_rate:
            continue
        weighted = a_weighted_samples(chunk, sample_rate)
        margin = sample_rate // 2
        central = weighted[margin:-margin]
        kept = central.shape[0]
        power_sum += np.sum(central * central, axis=0)
        sample_sum += kept
    if sample_sum == 0:
        raise ValueError("Không đủ dữ liệu để tính RMS A-weighted.")
    return np.sqrt(power_sum / sample_sum)


def self_noise_report(
    paths: list[Path],
    ambient_noise_dba: float,
    sensitivities_dbfs_pa: list[float],
    reference_spl_db: float,
    reviewed_clean: bool,
    analysis_cache: list[list[dict]] | None = None,
) -> dict:
    if len(paths) != SELF_NOISE_REPEATS:
        raise ValueError(f"MIC-006 cần đúng {SELF_NOISE_REPEATS} lần thu.")
    if len(sensitivities_dbfs_pa) != CHANNELS:
        raise ValueError("Cần sensitivity MIC-004 đã hiệu chuẩn cho cả hai kênh.")

    per_repeat: list[list[dict]] = analysis_cache if analysis_cache is not None else [[], []]
    if analysis_cache is None:
        for path in paths:
            samples, sample_rate = read_pcm16(path)
            if sample_rate != SAMPLE_RATE or samples.shape[1] != CHANNELS:
                raise ValueError(f"{path.name}: MIC-006 yêu cầu {SAMPLE_RATE} Hz, stereo.")
            duration = samples.shape[0] / sample_rate
            if duration < SELF_NOISE_CAPTURE_SECONDS - 0.5:
                raise ValueError(f"{path.name}: bản thu chỉ dài {duration:.1f}s; cần ít nhất {SELF_NOISE_CAPTURE_SECONDS - 0.5:.1f}s.")
            margin = int(0.5 * sample_rate)
            samples = samples[margin:-margin]
            hard_clip_by_channel = np.any(np.abs(samples) >= 1.0, axis=0)
            samples = samples - np.mean(samples, axis=0, keepdims=True)
            raw_rms = np.sqrt(np.mean(samples * samples, axis=0))
            weighted_rms = a_weighted_rms_chunked(samples, sample_rate)
            peak = np.max(np.abs(samples), axis=0)
            for channel in range(CHANNELS):
                per_repeat[channel].append({
                    "wav_file": str(path),
                    "duration_s": duration,
                    "rms_dbfs": 20.0 * math.log10(max(float(raw_rms[channel]), 1e-15)),
                    "a_weighted_rms_dbfs": 20.0 * math.log10(max(float(weighted_rms[channel]), 1e-15)),
                    "peak_dbfs": 20.0 * math.log10(max(float(peak[channel]), 1e-15)),
                    "hard_clip_detected": bool(hard_clip_by_channel[channel]),
                })

    channels = []
    for index in range(CHANNELS):
        repeats = per_repeat[index]
        rms_dbfs = 10.0 * math.log10(sum(10.0 ** (item["rms_dbfs"] / 10.0) for item in repeats) / len(repeats))
        a_dbfs = 10.0 * math.log10(sum(10.0 ** (item["a_weighted_rms_dbfs"] / 10.0) for item in repeats) / len(repeats))
        equivalent_noise_spl = a_dbfs - sensitivities_dbfs_pa[index] + 94.0
        estimated_snr = reference_spl_db - equivalent_noise_spl
        pass_snr = estimated_snr >= SELF_NOISE_SNR_LIMIT_DBA
        pass_no_clipping = not any(item["hard_clip_detected"] for item in repeats)
        channels.append({
            "channel": index + 1,
            "sensitivity_dbfs_per_pa": sensitivities_dbfs_pa[index],
            "rms_noise_dbfs": rms_dbfs,
            "a_weighted_noise_dbfs": a_dbfs,
            "estimated_equivalent_noise_db_spl_a": equivalent_noise_spl,
            "reference_signal_spl_db": reference_spl_db,
            "estimated_snr_dba": estimated_snr,
            "repeats": repeats,
            "pass_snr": pass_snr,
            "pass_no_abnormal_noise_review": reviewed_clean,
            "pass_no_clipping": pass_no_clipping,
            "pass": pass_snr and reviewed_clean and pass_no_clipping,
        })
    environment_ok = ambient_noise_dba <= SELF_NOISE_AMBIENT_LIMIT_DBA
    return {
        "test_id": SELF_NOISE_ID,
        "method": "Three 60-second captures; per-channel RMS and A-weighted digital noise; equivalent dB SPL and SNR are estimates derived from MIC-004 sensitivity.",
        "sample_rate_hz": SAMPLE_RATE,
        "capture_duration_s_each": SELF_NOISE_CAPTURE_SECONDS,
        "repeat_count": SELF_NOISE_REPEATS,
        "ambient_noise_dba": ambient_noise_dba,
        "ambient_noise_limit_dba": SELF_NOISE_AMBIENT_LIMIT_DBA,
        "environment_pass": environment_ok,
        "snr_acceptance_min_dba": SELF_NOISE_SNR_LIMIT_DBA,
        "reference_signal_spl_db": reference_spl_db,
        "reviewed_no_abnormal_click_pop_noise": reviewed_clean,
        "channels": channels,
        "_analysis_cache": per_repeat,
        "verdict": "PASS" if environment_ok and all(channel["pass"] for channel in channels) else "FAIL",
        "limitations": [
            "The capture includes both microphone self-noise and residual acoustic ambient noise; it does not isolate electronic self-noise.",
            "Equivalent dB SPL and SNR are estimates using MIC-004 sensitivity and A-weighted output noise; use the same bandwidth and fixed DSP settings.",
            "A-weighted noise is digitally estimated; the acoustic ambient dBA condition must be measured with a calibrated sound level meter.",
            "The measurement is of the two processed USB output channels, not separate raw microphone capsules.",
        ],
    }


def channel_report(signal_path: Path, noise_path: Path) -> dict:
    signal_data, signal_rate = read_pcm16(signal_path)
    noise_data, noise_rate = read_pcm16(noise_path)
    if signal_rate != noise_rate:
        raise ValueError("Sample rate của hai bản thu không giống nhau.")
    if signal_data.shape[1] != noise_data.shape[1]:
        raise ValueError("Số kênh của hai bản thu không giống nhau.")
    if signal_rate != SAMPLE_RATE or signal_data.shape[1] != CHANNELS:
        raise ValueError(f"MIC-007 yêu cầu luồng {SAMPLE_RATE} Hz, {CHANNELS} kênh.")
    signal_duration = signal_data.shape[0] / signal_rate
    noise_duration = noise_data.shape[0] / noise_rate
    # Omit the first and last half-second from each clip to avoid start/stop transients.
    margin = int(0.5 * signal_rate)
    signal_data = signal_data[margin:-margin] if signal_data.shape[0] > 2 * margin else signal_data
    noise_data = noise_data[margin:-margin] if noise_data.shape[0] > 2 * margin else noise_data
    signal_rms = a_weighted_rms(signal_data, signal_rate)
    noise_rms = a_weighted_rms(noise_data, noise_rate)
    channels = []
    for idx, (sig, noi) in enumerate(zip(signal_rms, noise_rms), start=1):
        # Tone-on RMS contains the stationary noise too; subtract its estimated power.
        signal_only_power = max(float(sig * sig - noi * noi), 0.0)
        snr = 10.0 * math.log10(signal_only_power / float(noi * noi)) if signal_only_power > 0 and noi > 0 else None
        channels.append({
            "channel": idx,
            "signal_plus_noise_rms_fs": float(sig),
            "signal_plus_noise_dbfs": 20 * math.log10(max(float(sig), 1e-15)),
            "noise_rms_fs": float(noi),
            "noise_dbfs": 20 * math.log10(max(float(noi), 1e-15)),
            "snr_dba": snr,
            "pass": bool(snr is not None and snr >= SNR_PASS_DB),
            "design_target_met": bool(snr is not None and snr >= SNR_TARGET_LOW_DB),
        })
    verdict = "PASS" if channels and all(ch["pass"] for ch in channels) else "FAIL"
    return {
        "test_id": TEST_ID,
        "method": "A-weighted RMS per output channel; tone-on signal power corrected by subtracting noise-only power.",
        "sample_rate_hz": signal_rate,
        "signal_duration_s": round(signal_duration, 3),
        "noise_duration_s": round(noise_duration, 3),
        "channels": channels,
        "acceptance_min_snr_dba": SNR_PASS_DB,
        "design_target_range_dba": [SNR_TARGET_LOW_DB, SNR_TARGET_HIGH_DB],
        "manufacturer_claim_dba": SNR_VENDOR_DB,
        "verdict": verdict,
    }


def sensitivity_report(paths: list[Path], measured_spl_db: float, reference_dbfs_pa: float) -> dict:
    if len(paths) != SENSITIVITY_REPEATS:
        raise ValueError(f"MIC-004 cần đúng {SENSITIVITY_REPEATS} lần thu.")
    pressure_pa = 20e-6 * (10.0 ** (measured_spl_db / 20.0))
    correction_db = 20.0 * math.log10(pressure_pa / 1.0)
    repeated_levels: list[list[float]] = [[], []]
    for path in paths:
        samples, sample_rate = read_pcm16(path)
        if sample_rate != SAMPLE_RATE or samples.shape[1] != CHANNELS:
            raise ValueError(f"{path.name}: MIC-004 yêu cầu {SAMPLE_RATE} Hz, stereo.")
        margin = int(0.5 * sample_rate)
        samples = samples[margin:-margin] if samples.shape[0] > 2 * margin else samples
        samples = samples - np.mean(samples, axis=0, keepdims=True)
        rms = np.sqrt(np.mean(samples * samples, axis=0))
        for channel, value in enumerate(rms):
            repeated_levels[channel].append(20.0 * math.log10(max(float(value), 1e-15)))

    channels = []
    for index, levels in enumerate(repeated_levels, start=1):
        sensitivities = [level - correction_db for level in levels]
        average = float(np.mean(sensitivities))
        channels.append({
            "channel": index,
            "rms_dbfs_repeats": levels,
            "sensitivity_dbfs_per_pa_repeats": sensitivities,
            "average_sensitivity_dbfs_per_pa": average,
            "stddev_db": float(np.std(sensitivities, ddof=1)),
            "difference_from_reference_db": average - reference_dbfs_pa,
            "pass": abs(average - reference_dbfs_pa) <= SENSITIVITY_TOLERANCE_DB,
        })
    return {
        "test_id": SENSITIVITY_ID,
        "method": "Per-channel RMS dBFS from three PCM16 captures; sensitivity = L_output - 20 log10(p / 1 Pa).",
        "sample_rate_hz": SAMPLE_RATE,
        "frequency_hz": 1000,
        "measured_spl_db_spl": measured_spl_db,
        "pressure_pa": pressure_pa,
        "reference_sensitivity_dbfs_per_pa": reference_dbfs_pa,
        "acceptance_tolerance_db": SENSITIVITY_TOLERANCE_DB,
        "channels": channels,
        "verdict": "PASS" if all(channel["pass"] for channel in channels) else "FAIL",
        "wav_files": [str(path) for path in paths],
    }


def make_log_chirp() -> np.ndarray:
    count = CHIRP_SECONDS * SAMPLE_RATE
    time_axis = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    log_ratio = math.log(FREQUENCY_MAX_HZ / FREQUENCY_MIN_HZ)
    phase = 2.0 * np.pi * FREQUENCY_MIN_HZ * CHIRP_SECONDS / log_ratio * (np.exp(time_axis * log_ratio / CHIRP_SECONDS) - 1.0)
    envelope = np.ones(count, dtype=np.float64)
    fade = int(0.03 * SAMPLE_RATE)
    envelope[:fade] = np.sin(np.linspace(0.0, np.pi / 2.0, fade)) ** 2
    envelope[-fade:] = np.sin(np.linspace(np.pi / 2.0, 0.0, fade)) ** 2
    return 0.1 * np.sin(phase) * envelope


def _smoothed_log_response(frequencies: np.ndarray, magnitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centers = np.geomspace(FREQUENCY_MIN_HZ, FREQUENCY_MAX_HZ, 49)
    levels = []
    for center in centers:
        half_band = 2.0 ** (1.0 / 24.0)
        mask = (frequencies >= center / half_band) & (frequencies <= center * half_band)
        values = magnitude[mask]
        levels.append(20.0 * np.log10(max(float(np.sqrt(np.mean(values * values))) if values.size else 1e-15, 1e-15)))
    return centers, np.asarray(levels)


def frequency_response_report(paths: list[Path], chirp: np.ndarray, reference_csv: Path | None) -> dict:
    if len(paths) != FREQUENCY_REPEATS:
        raise ValueError(f"MIC-005 cần đúng {FREQUENCY_REPEATS} lần thu.")
    baseline_frequency = baseline_db = None
    if reference_csv is not None:
        with reference_csv.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not {"frequency_hz", "reference_db"}.issubset(reader.fieldnames):
                raise ValueError("CSV reference cần có hai cột: frequency_hz,reference_db.")
            rows = [(float(row["frequency_hz"]), float(row["reference_db"])) for row in reader if row.get("frequency_hz") and row.get("reference_db")]
        rows.sort()
        if len(rows) < 2 or rows[0][0] > FREQUENCY_MIN_HZ or rows[-1][0] < FREQUENCY_MAX_HZ:
            raise ValueError("Reference CSV cần ít nhất hai điểm và phải bao phủ 100 Hz–16 kHz.")
        baseline_frequency = np.asarray([row[0] for row in rows], dtype=np.float64)
        baseline_db = np.asarray([row[1] for row in rows], dtype=np.float64)

    chirp_spectrum = np.fft.rfft(chirp)
    chirp_magnitude = np.abs(chirp_spectrum)
    measured_runs = [[], []]
    log_freqs = None
    fft_size = 1 << math.ceil(math.log2(2 * len(chirp)))
    chirp_fft_for_match = np.fft.rfft(chirp, n=fft_size)
    for path in paths:
        samples, sample_rate = read_pcm16(path)
        if sample_rate != SAMPLE_RATE or samples.shape[1] != CHANNELS:
            raise ValueError(f"{path.name}: MIC-005 yêu cầu {SAMPLE_RATE} Hz, stereo.")
        valid_lags = samples.shape[0] - len(chirp) + 1
        if valid_lags <= 0:
            raise ValueError(f"{path.name}: bản thu ngắn hơn tone sweep {CHIRP_SECONDS} giây.")
        channel_curves = []
        for channel in range(CHANNELS):
            signal = samples[:, channel] - np.mean(samples[:, channel])
            correlation = np.fft.irfft(np.fft.rfft(signal, n=fft_size) * np.conj(chirp_fft_for_match), n=fft_size)
            start = int(np.argmax(np.abs(correlation[:valid_lags])))
            segment = signal[start:start + len(chirp)]
            response_magnitude = np.abs(np.fft.rfft(segment)) / np.maximum(chirp_magnitude, 1e-15)
            frequencies = np.fft.rfftfreq(len(chirp), d=1.0 / sample_rate)
            centers, levels = _smoothed_log_response(frequencies, response_magnitude)
            ref_at_1k = float(np.interp(np.log(1000.0), np.log(centers), levels))
            levels = levels - ref_at_1k
            channel_curves.append(levels)
            log_freqs = centers
        for channel in range(CHANNELS):
            measured_runs[channel].append(channel_curves[channel])

    result_channels = []
    overall_pass = reference_csv is not None
    for channel_index, runs in enumerate(measured_runs, start=1):
        average_curve = np.mean(np.vstack(runs), axis=0)
        channel_result = {
            "channel": channel_index,
            "frequency_hz": log_freqs.tolist(),
            "measured_response_db_relative_1khz": average_curve.tolist(),
            "repeat_curves_db": [run.tolist() for run in runs],
            "pass_300hz_8khz": None,
            "minimum_deviation_100hz_16khz_db": None,
            "pass_wideband_drop": None,
        }
        if baseline_frequency is not None and baseline_db is not None:
            reference_curve = np.interp(np.log(log_freqs), np.log(baseline_frequency), baseline_db)
            reference_curve -= float(np.interp(np.log(1000.0), np.log(baseline_frequency), baseline_db))
            deviation = average_curve - reference_curve
            strict = (log_freqs >= FREQUENCY_STRICT_BAND[0]) & (log_freqs <= FREQUENCY_STRICT_BAND[1])
            wide = (log_freqs >= FREQUENCY_MIN_HZ) & (log_freqs <= FREQUENCY_MAX_HZ)
            pass_strict = bool(np.all(np.abs(deviation[strict]) <= FREQUENCY_STRICT_TOLERANCE_DB))
            minimum_wide = float(np.min(deviation[wide]))
            pass_wide = minimum_wide >= -FREQUENCY_WIDE_DROP_DB
            channel_result.update({
                "reference_response_db_relative_1khz": reference_curve.tolist(),
                "deviation_db": deviation.tolist(),
                "pass_300hz_8khz": pass_strict,
                "minimum_deviation_100hz_16khz_db": minimum_wide,
                "pass_wideband_drop": pass_wide,
            })
            overall_pass = overall_pass and pass_strict and pass_wide
        result_channels.append(channel_result)

    return {
        "test_id": FREQUENCY_ID,
        "method": "Logarithmic sine sweep transfer-magnitude response, normalized to 1 kHz; three repeated captures per USB output channel.",
        "sample_rate_hz": SAMPLE_RATE,
        "capture_duration_s": FREQUENCY_CAPTURE_SECONDS,
        "chirp_duration_s": CHIRP_SECONDS,
        "sweep_hz": [FREQUENCY_MIN_HZ, FREQUENCY_MAX_HZ],
        "reference_csv": str(reference_csv) if reference_csv else None,
        "acceptance": {
            "300hz_8khz_max_abs_deviation_db": FREQUENCY_STRICT_TOLERANCE_DB,
            "100hz_16khz_max_drop_db": FREQUENCY_WIDE_DROP_DB,
        },
        "channels": result_channels,
        "verdict": "PASS" if overall_pass else ("NOT EVALUATED: import reference CSV" if reference_csv is None else "FAIL"),
        "wav_files": [str(path) for path in paths],
    }


def thd_report(path: Path, measured_spl_db: float, nominal_level_db: int) -> dict:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("MIC-008 yêu cầu WAV PCM16.")
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = np.frombuffer(wav.readframes(frame_count), dtype="<i2").reshape(-1, channels)
    if sample_rate != SAMPLE_RATE or channels != CHANNELS:
        raise ValueError(f"MIC-008 yêu cầu {SAMPLE_RATE} Hz, stereo.")
    clipped_mask = (raw == 32767) | (raw == -32768)
    near_clip_mask = np.abs(raw.astype(np.int32)) >= 32760
    clipped_percent = np.count_nonzero(clipped_mask, axis=0) / raw.shape[0] * 100.0
    near_clip_percent = np.count_nonzero(near_clip_mask, axis=0) / raw.shape[0] * 100.0

    samples = raw.astype(np.float64) / 32768.0
    margin = int(1.0 * sample_rate)
    samples = samples[margin:-margin] if samples.shape[0] > 2 * margin else samples
    time_axis = np.arange(samples.shape[0], dtype=np.float64) / sample_rate
    channel_results = []
    for channel in range(CHANNELS):
        signal = samples[:, channel] - np.mean(samples[:, channel])
        window = np.hanning(len(signal))
        nfft = 1 << math.ceil(math.log2(len(signal) * 2))
        spectrum = np.abs(np.fft.rfft(signal * window, n=nfft))
        frequencies = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
        search = np.flatnonzero((frequencies >= 990.0) & (frequencies <= 1010.0))
        if not search.size:
            raise ValueError("Không tìm thấy dải tìm tone cơ bản 1 kHz.")
        peak_index = int(search[np.argmax(spectrum[search])])
        if 0 < peak_index < len(spectrum) - 1:
            left, center, right = np.log(np.maximum(spectrum[peak_index - 1:peak_index + 2], 1e-30))
            denom = left - 2.0 * center + right
            peak_offset = 0.5 * (left - right) / denom if abs(denom) > 1e-15 else 0.0
        else:
            peak_offset = 0.0
        fundamental_hz = float((peak_index + peak_offset) * sample_rate / nfft)

        amplitudes = []
        for harmonic in range(1, THD_HARMONIC_COUNT + 1):
            frequency = fundamental_hz * harmonic
            if frequency >= sample_rate / 2:
                break
            phase = 2.0 * np.pi * frequency * time_axis
            design = np.column_stack((np.sin(phase), np.cos(phase), np.ones_like(phase)))
            coefficients, *_ = np.linalg.lstsq(design, signal, rcond=None)
            amplitudes.append(float(np.hypot(coefficients[0], coefficients[1])))
        fundamental = amplitudes[0] if amplitudes else 0.0
        harmonic_rms = math.sqrt(sum(amplitude * amplitude for amplitude in amplitudes[1:]))
        thd_percent = harmonic_rms / fundamental * 100.0 if fundamental > 0 else None
        channel_results.append({
            "channel": channel + 1,
            "fundamental_hz": fundamental_hz,
            "fundamental_rms_dbfs": 20.0 * math.log10(max(fundamental / math.sqrt(2.0), 1e-15)),
            "harmonic_peak_amplitudes_fs": amplitudes,
            "thd_percent": thd_percent,
            "fundamental_detected": fundamental > 1e-9,
            "hard_clip_detected": bool(clipped_percent[channel] > 0.0),
            "hard_clipped_sample_percent": float(clipped_percent[channel]),
            "near_clip_sample_percent": float(near_clip_percent[channel]),
        })

    limit = THD_LIMIT_PERCENT[nominal_level_db]
    for channel in channel_results:
        channel["pass_thd"] = None if limit is None else bool(channel["thd_percent"] is not None and channel["thd_percent"] <= limit)
        channel["pass_no_clipping"] = not channel["hard_clip_detected"]
        channel["pass_signal_present"] = channel["fundamental_detected"]
        channel["pass"] = channel["pass_signal_present"] and channel["pass_no_clipping"] and (channel["pass_thd"] is not False)
    return {
        "test_id": THD_ID,
        "measured_spl_db_spl": measured_spl_db,
        "nominal_spl_db_spl": nominal_level_db,
        "sample_rate_hz": sample_rate,
        "capture_duration_s": frame_count / sample_rate,
        "fundamental_hz_target": 1000,
        "harmonics_included": len(channel_results[0]["harmonic_peak_amplitudes_fs"]) - 1,
        "thd_limit_percent": limit,
        "hard_clipped_sample_percent_by_channel": clipped_percent.tolist(),
        "near_clip_sample_percent_by_channel": near_clip_percent.tolist(),
        "channels": channel_results,
        "wav_file": str(path),
    }


class MicSNRApp:
    STEP_NAMES = ("1 · Chuẩn bị", "2 · Hiệu chuẩn 94 dB SPL", "3 · Thu tín hiệu", "4 · Thu nhiễu nền", "5 · Kết quả")

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("HK MIC · Kiểm tra âm thanh")
        root.geometry("1120x900")
        root.minsize(900, 680)
        self.sources: list[str] = []
        self.sinks: list[str] = []
        self.step = 0
        self.capture_process: subprocess.Popen | None = None
        self.play_process: subprocess.Popen | None = None
        self.record_kind: str | None = None
        self.record_started = 0.0
        self.record_path: Path | None = None
        self.signal_path: Path | None = None
        self.noise_path: Path | None = None
        self.report: dict | None = None
        self.sensitivity_paths: list[Path] = []
        self.sensitivity_report_data: dict | None = None
        self.sensitivity_active = False
        self.sensitivity_repeat_index = 1
        self.sensitivity_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.frequency_paths: list[Path] = []
        self.frequency_report_data: dict | None = None
        self.frequency_active = False
        self.frequency_repeat_index = 1
        self.frequency_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.frequency_reference_csv: Path | None = None
        self.thd_results: dict[int, dict] = {}
        self.thd_active = False
        self.thd_active_level: int | None = None
        self.thd_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.self_noise_paths: list[Path] = []
        self.self_noise_report_data: dict | None = None
        self.self_noise_analysis_cache: list[list[dict]] | None = None
        self.self_noise_sensitivity_source = "Nhập thủ công"
        self.self_noise_active = False
        self.self_noise_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.self_noise_duration = CAPTURE_SECONDS
        self.self_noise_source_used = ""
        self.chirp_path = Path(tempfile.gettempdir()) / "mic005_logchirp_100hz_16khz_48k_stereo.wav"
        self.chirp_samples = make_log_chirp()
        self.test_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.tone_path = Path(tempfile.gettempdir()) / "mic007_1khz_48k_stereo.wav"
        self.capture_buttons: dict[str, ttk.Button] = {}
        self.capture_stop_buttons: dict[str, ttk.Button] = {}

        self.source_var = tk.StringVar()
        self.sink_var = tk.StringVar()
        self.output_dir_var = tk.StringVar(value=str(Path.home() / "AudioRecordings" / "MIC-007"))
        self.dut_var = tk.StringVar(value="HK-ARRAYMIC-V3.2-4")
        self.serial_var = tk.StringVar()
        self.tester_var = tk.StringVar()
        self.spl_var = tk.StringVar(value="94.0")
        self.setup_check_vars = [tk.BooleanVar(value=False) for _ in range(4)]
        self.calibration_ok_var = tk.BooleanVar(value=False)
        self.timer_var = tk.StringVar(value="00:00 / 00:10")
        self.status_var = tk.StringVar(value="Sẵn sàng")
        self.progress_var = tk.StringVar(value="Bước 1 / 5")
        self.sens_spl_var = tk.StringVar(value="94.0")
        self.sens_reference_var = tk.StringVar(value=f"{SENSITIVITY_REFERENCE_DBFS_PA:.1f}")
        self.sens_spl_var.trace_add("write", lambda *_: self._update_sensitivity_controls())
        self.sens_reference_var.trace_add("write", lambda *_: self._update_sensitivity_controls())
        self.source_var.trace_add("write", lambda *_: self._update_sensitivity_controls())
        self.sink_var.trace_add("write", lambda *_: self._update_sensitivity_controls())
        self.sens_check_vars = [tk.BooleanVar(value=False) for _ in range(4)]
        self.sens_status_var = tk.StringVar(value="Chưa bắt đầu MIC-004")
        self.sens_progress_var = tk.StringVar(value=f"0 / {SENSITIVITY_REPEATS} lượt")
        self.frequency_spl_var = tk.StringVar(value="94.0")
        self.frequency_reference_var = tk.StringVar(value="")
        self.frequency_check_vars = [tk.BooleanVar(value=False) for _ in range(4)]
        self.frequency_status_var = tk.StringVar(value="Chưa bắt đầu MIC-005")
        self.frequency_progress_var = tk.StringVar(value=f"0 / {FREQUENCY_REPEATS} lượt")
        self.frequency_spl_var.trace_add("write", lambda *_: self._update_frequency_controls())
        self.source_var.trace_add("write", lambda *_: self._update_frequency_controls())
        self.sink_var.trace_add("write", lambda *_: self._update_frequency_controls())
        self.source_var.trace_add("write", lambda *_: self._update_thd_controls())
        self.sink_var.trace_add("write", lambda *_: self._update_thd_controls())
        self.thd_setup_vars = [tk.BooleanVar(value=False) for _ in range(3)]
        self.thd_spl_vars = {level: tk.StringVar(value=f"{level:.1f}") for level in THD_LEVELS}
        self.thd_confirm_vars = {level: tk.BooleanVar(value=False) for level in THD_LEVELS}
        self.thd_status_vars = {level: tk.StringVar(value="Chưa thu") for level in THD_LEVELS}
        for variable in self.thd_spl_vars.values():
            variable.trace_add("write", lambda *_: self._update_thd_controls())
        self.thd_report_data: dict | None = None
        self.thd_status_var = tk.StringVar(value="Chuẩn bị phép đo MIC-008")
        self.thd_setup_vars[0].trace_add("write", lambda *_: self._update_thd_controls())
        self.thd_setup_vars[1].trace_add("write", lambda *_: self._update_thd_controls())
        self.thd_setup_vars[2].trace_add("write", lambda *_: self._update_thd_controls())
        self.source_var.trace_add("write", lambda *_: self._update_thd_controls())
        self.sink_var.trace_add("write", lambda *_: self._update_thd_controls())
        self.self_noise_ambient_var = tk.StringVar(value="")
        self.self_noise_sensitivity_vars = [tk.StringVar(value="") for _ in range(CHANNELS)]
        self.self_noise_reference_var = tk.StringVar(value=f"{SELF_NOISE_REFERENCE_SPL_DB:.1f}")
        self.self_noise_setup_vars = [tk.BooleanVar(value=False) for _ in range(3)]
        self.self_noise_review_var = tk.BooleanVar(value=False)
        self.self_noise_setup_checks: list[ttk.Checkbutton] = []
        self.self_noise_setup_entries: list[ttk.Entry] = []
        self.self_noise_status_var = tk.StringVar(value="Chưa bắt đầu MIC-006")
        self.self_noise_repeat_status_vars = [tk.StringVar(value="Chưa thu") for _ in range(SELF_NOISE_REPEATS)]
        self.self_noise_ambient_var.trace_add("write", lambda *_: self._update_self_noise_controls())
        self.self_noise_reference_var.trace_add("write", lambda *_: self._update_self_noise_controls())
        for variable in self.self_noise_sensitivity_vars:
            variable.trace_add("write", lambda *_: self._update_self_noise_controls())
        for variable in self.self_noise_setup_vars:
            variable.trace_add("write", lambda *_: self._update_self_noise_controls())
        self.self_noise_review_var.trace_add("write", lambda *_: self._update_self_noise_controls())
        self.source_var.trace_add("write", lambda *_: self._update_self_noise_controls())

        self._build_ui()
        self.refresh_devices()
        self._show_step(0)
        self._log("Sẵn sàng. Bài test đo SNR dBA trên hai kênh USB output.")
        self.root.after(200, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        shell = ttk.Frame(self.root, padding=8)
        shell.pack(fill="both", expand=True)
        self.notebook = ttk.Notebook(shell)
        self.notebook.pack(fill="both", expand=True)
        snr_tab = ttk.Frame(self.notebook, padding=8)
        sensitivity_tab = ttk.Frame(self.notebook, padding=8)
        frequency_tab = ttk.Frame(self.notebook, padding=8)
        thd_tab = ttk.Frame(self.notebook, padding=8)
        self_noise_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(snr_tab, text="SNR · MIC-007")
        self.notebook.add(sensitivity_tab, text="Sensitivity · MIC-004")
        self.notebook.add(frequency_tab, text="Frequency Response · MIC-005")
        self.notebook.add(thd_tab, text="THD · MIC-008")
        self.notebook.add(self_noise_tab, text="Self-noise · MIC-006")
        root_frame = snr_tab
        header = ttk.Frame(root_frame)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="MIC-007: Signal-to-Noise Ratio (SNR)", font=("TkDefaultFont", 18, "bold")).pack(side="left")
        ttk.Label(header, text="CRITICAL", foreground="#087f4f", font=("TkDefaultFont", 10, "bold")).pack(side="right")
        self.progress_bar = ttk.Progressbar(root_frame, maximum=5, value=1)
        self.progress_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(root_frame, textvariable=self.progress_var, foreground="#476578").pack(anchor="e", pady=(0, 8))

        self.step_nav = ttk.Frame(root_frame)
        self.step_nav.pack(fill="x", pady=(0, 8))
        self.nav_buttons = []
        for idx, title in enumerate(self.STEP_NAMES):
            button = ttk.Button(self.step_nav, text=title, command=lambda i=idx: self._navigate(i))
            button.pack(side="left", fill="x", expand=True, padx=2)
            self.nav_buttons.append(button)

        self.content = ttk.Frame(root_frame)
        self.content.pack(fill="both", expand=True)
        self.pages: list[ttk.Frame] = []
        for _ in self.STEP_NAMES:
            page = ttk.Frame(self.content)
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.pages.append(page)
        self._build_setup_page(self.pages[0])
        self._build_calibration_page(self.pages[1])
        self._build_capture_page(self.pages[2], is_signal=True)
        self._build_capture_page(self.pages[3], is_signal=False)
        self._build_result_page(self.pages[4])

        footer = ttk.Frame(root_frame)
        footer.pack(fill="x", pady=(8, 0))
        self.back_button = ttk.Button(footer, text="← Quay lại", command=self._back)
        self.back_button.pack(side="left")
        self.next_button = ttk.Button(footer, text="Tiếp theo →", command=self._next)
        self.next_button.pack(side="right")
        log_frame = ttk.LabelFrame(root_frame, text="Log tiến trình", padding=6)
        log_frame.pack(fill="x", pady=(8, 0))
        self.log_text = tk.Text(log_frame, height=5, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.log_text.tag_configure("info", foreground="#355b6b")
        self.log_text.tag_configure("ok", foreground="#24784f")
        self.log_text.tag_configure("warn", foreground="#9b6515")
        self.log_text.tag_configure("error", foreground="#b33832")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")
        self._build_sensitivity_tab(sensitivity_tab)
        self._build_frequency_tab(frequency_tab)
        self._build_thd_tab(thd_tab)
        self._build_self_noise_tab(self_noise_tab)

    def _section(self, page, title: str, body: str):
        ttk.Label(page, text=title, font=("TkDefaultFont", 15, "bold")).pack(anchor="w", pady=(4, 8))
        ttk.Label(page, text=body, wraplength=930, justify="left").pack(anchor="w", fill="x", pady=(0, 8))

    def _build_setup_page(self, page):
        self._section(page, "Bước 1 — Chuẩn bị thiết bị và điều kiện đo", "Mục tiêu: đo SNR của luồng âm thanh USB ở điều kiện 1 kHz / 94 dB SPL. Giữ nguyên gain, DSP, vị trí và cấu hình giữa hai lần thu.")
        device = ttk.LabelFrame(page, text="Thông tin phiên đo", padding=9)
        device.pack(fill="x", pady=5)
        ttk.Label(device, text="Input source").grid(row=0, column=0, sticky="w")
        self.source_combo = ttk.Combobox(device, textvariable=self.source_var, state="readonly", width=63)
        self.source_combo.grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(device, text="Làm mới", command=self.refresh_devices).grid(row=0, column=2)
        ttk.Label(device, text="Output sink / loa").grid(row=1, column=0, sticky="w", pady=(7, 0))
        self.sink_combo = ttk.Combobox(device, textvariable=self.sink_var, state="readonly")
        self.sink_combo.grid(row=1, column=1, columnspan=2, sticky="ew", padx=6, pady=(7, 0))
        ttk.Label(device, text="DUT / model").grid(row=2, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(device, textvariable=self.dut_var).grid(row=2, column=1, sticky="ew", padx=6, pady=(7, 0))
        ttk.Label(device, text="Serial / ID").grid(row=3, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(device, textvariable=self.serial_var).grid(row=3, column=1, sticky="ew", padx=6, pady=(7, 0))
        ttk.Label(device, text="Tester").grid(row=4, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(device, textvariable=self.tester_var).grid(row=4, column=1, sticky="ew", padx=6, pady=(7, 0))
        ttk.Label(device, text="Thư mục lưu").grid(row=5, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(device, textvariable=self.output_dir_var).grid(row=5, column=1, sticky="ew", padx=6, pady=(7, 0))
        ttk.Button(device, text="Chọn…", command=self._choose_folder).grid(row=5, column=2, pady=(7, 0))
        device.columnconfigure(1, weight=1)

        checklist = ttk.LabelFrame(page, text="Checklist — đánh dấu sau khi đã xác nhận", padding=9)
        checklist.pack(fill="x", pady=8)
        texts = (
            "Đã xác nhận đúng thiết bị HK MIC; không dùng microphone khác làm input.",
            "Đã nối loa và sound level meter / reference microphone; đặt đầu đo tại vị trí capsule DUT.",
            "Đã cố định hướng, khoảng cách, volume và cấu hình DSP/gain; sẽ không thay đổi đến hết bài.",
            "Phòng và DUT đã ổn định; luồng USB là 48 kHz / 16-bit / 2 kênh.",
        )
        for idx, text in enumerate(texts):
            ttk.Checkbutton(checklist, text=text, variable=self.setup_check_vars[idx], command=self._update_nav).pack(anchor="w", pady=2)
        ttk.Label(page, text="Lưu ý: MIC-007 kiểm tra hai kênh đầu ra USB sau xử lý. Kết quả không đại diện trực tiếp cho SNR riêng của từng capsule MEMS.", wraplength=930, foreground="#9b6515").pack(anchor="w", pady=7)

    def _build_calibration_page(self, page):
        self._section(page, "Bước 2 — Đặt mức âm 1 kHz ở 94 dB SPL", "Phát tone thử qua loa. Dùng sound level meter/reference microphone tại vị trí microphone của DUT, điều chỉnh volume amplifier/loa đến 94 dB SPL. Không dùng mức volume của máy tính thay cho phép đo SPL.")
        box = ttk.LabelFrame(page, text="Tone hiệu chuẩn", padding=12)
        box.pack(fill="x", pady=8)
        ttk.Label(box, text="Tần số: 1,000 Hz    ·    Mức file: 0.1 FS peak    ·    Phát qua output sink đã chọn").pack(anchor="w")
        buttons = ttk.Frame(box)
        buttons.pack(anchor="w", pady=12)
        self.tone_button = ttk.Button(buttons, text="▶ Phát tone 30 giây", command=self.play_calibration_tone)
        self.tone_button.pack(side="left")
        self.stop_tone_button = ttk.Button(buttons, text="■ Dừng tone", command=self.stop_playback, state="disabled")
        self.stop_tone_button.pack(side="left", padx=8)
        level = ttk.Frame(box)
        level.pack(anchor="w", pady=(2, 7))
        ttk.Label(level, text="SPL đã đo tại vị trí DUT:").pack(side="left")
        ttk.Entry(level, textvariable=self.spl_var, width=8).pack(side="left", padx=6)
        ttk.Label(level, text="dB SPL (điều kiện mục tiêu 94 ± 1 dB)").pack(side="left")
        ttk.Checkbutton(box, text="Tôi đã đo và xác nhận mức SPL phù hợp; đã dừng tone hiệu chuẩn.", variable=self.calibration_ok_var, command=self._update_nav).pack(anchor="w", pady=(5, 0))
        ttk.Label(page, text="Nếu mức đo chưa đạt, điều chỉnh loa rồi phát lại. Sau khi xác nhận, không đổi volume hoặc vị trí trong hai lần thu.", wraplength=930, foreground="#476578").pack(anchor="w", pady=8)

    def _build_capture_page(self, page, is_signal: bool):
        if is_signal:
            title = "Bước 3 — Thu tín hiệu 1 kHz"
            body = "Đảm bảo tone có thể phát ở mức đã hiệu chuẩn 94 dB SPL. Bấm bắt đầu: chương trình sẽ thu 10 giây đồng thời phát tone 1 kHz. Giữ im lặng và không chạm DUT/loa."
            button_text = "● Thu tín hiệu + phát tone"
            self.signal_status_var = tk.StringVar(value="Chưa thu tín hiệu")
            status_var = self.signal_status_var
        else:
            title = "Bước 4 — Thu nhiễu nền (không có tín hiệu)"
            body = "Tắt loa hoặc dừng nguồn âm 1 kHz. Giữ nguyên DUT, gain, DSP và vị trí. Chờ môi trường ổn định rồi thu 10 giây noise-only. Không rút nguồn hoặc đổi input."
            button_text = "● Thu nhiễu nền"
            self.noise_status_var = tk.StringVar(value="Chưa thu nhiễu nền")
            status_var = self.noise_status_var
        self._section(page, title, body)
        box = ttk.LabelFrame(page, text="Capture 48 kHz · stereo · PCM16", padding=12)
        box.pack(fill="x", pady=8)
        kind = "signal" if is_signal else "noise"
        self.capture_buttons[kind] = ttk.Button(box, text=button_text, command=lambda k=kind: self.start_capture(k))
        self.capture_buttons[kind].pack(side="left")
        self.capture_stop_buttons[kind] = ttk.Button(box, text="■ Dừng", command=self.stop_capture, state="disabled")
        self.capture_stop_buttons[kind].pack(side="left", padx=8)
        ttk.Label(box, textvariable=self.timer_var, font=("TkDefaultFont", 13, "bold")).pack(side="left", padx=10)
        ttk.Label(page, textvariable=status_var, wraplength=930, foreground="#476578").pack(anchor="w", pady=8)
        ttk.Label(page, text=f"Thời lượng cố định: {CAPTURE_SECONDS} giây. Có thể thu lại; chương trình sẽ dùng lần thu mới nhất.", foreground="#476578").pack(anchor="w")

    def _build_result_page(self, page):
        self._section(page, "Bước 5 — Kết quả MIC-007", "SNR được tính riêng cho từng kênh USB output bằng A-weighted RMS của tone-on và noise-only. PASS yêu cầu từng kênh đạt ít nhất 55 dBA.")
        criteria = ttk.LabelFrame(page, text="Tiêu chí", padding=9)
        criteria.pack(fill="x", pady=5)
        ttk.Label(criteria, text="Pass: SNR ≥ 55 dBA trên cả hai kênh    ·    Mục tiêu thiết kế: 61–63 dBA    ·    Thông số hãng công bố: 64 dBA").pack(anchor="w")
        ttk.Label(criteria, text="Cùng sample rate, weighting, cách tính RMS và cấu hình gain/DSP cho hai bản thu.", foreground="#476578").pack(anchor="w", pady=(4, 0))
        self.result_text = tk.Text(page, height=14, wrap="word", state="disabled", font=("TkFixedFont", 10), padx=8, pady=8)
        self.result_text.pack(fill="both", expand=True, pady=7)
        controls = ttk.Frame(page)
        controls.pack(fill="x")
        self.save_report_button = ttk.Button(controls, text="Lưu báo cáo JSON", command=self.save_report, state="disabled")
        self.save_report_button.pack(side="left")
        ttk.Button(controls, text="Làm lại MIC-007", command=self.reset_test).pack(side="left", padx=8)
        ttk.Label(page, text="SNR của luồng USB đã qua DSP phụ thuộc vào cấu hình/module; không được diễn giải thành phép đo raw SNR từng capsule.", wraplength=930, foreground="#9b6515").pack(anchor="w", pady=(7, 0))

    def _build_sensitivity_tab(self, page):
        self._section(page, "MIC-004 — Sensitivity Measurement", "Tham chiếu IEC 60268-4 – Sensitivity. Đánh giá độ nhạy ở 1 kHz, 94 dB SPL, khoảng cách 1 m, góc 0°, trường tự do. Quy trình thu ba lần; mỗi lần ghi stereo để tính riêng CH1 và CH2.")
        device = ttk.LabelFrame(page, text="Thiết bị dùng chung", padding=8)
        device.pack(fill="x", pady=4)
        ttk.Label(device, text="Input HK MIC").grid(row=0, column=0, sticky="w")
        self.sens_source_combo = ttk.Combobox(device, textvariable=self.source_var, state="readonly", width=58)
        self.sens_source_combo.grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(device, text="Làm mới", command=self.refresh_devices).grid(row=0, column=2)
        ttk.Label(device, text="Output loa").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.sens_sink_combo = ttk.Combobox(device, textvariable=self.sink_var, state="readonly")
        self.sens_sink_combo.grid(row=1, column=1, columnspan=2, sticky="ew", padx=6, pady=(5, 0))
        device.columnconfigure(1, weight=1)

        calibration = ttk.LabelFrame(page, text="1. Setup âm học và hiệu chuẩn", padding=8)
        calibration.pack(fill="x", pady=4)
        ttk.Label(calibration, text="Thiết bị theo test plan: calibrated reference microphone, acoustic speaker, audio analyzer / sound level meter.", wraplength=930).pack(anchor="w")
        ttk.Label(calibration, text="Đặt DUT cách loa 1 m, hướng 0°, môi trường free-field. Đo tại vị trí DUT và điều chỉnh tone 1 kHz đến 94 ± 1 dB SPL.", wraplength=930).pack(anchor="w", pady=(4, 6))
        tone_controls = ttk.Frame(calibration)
        tone_controls.pack(anchor="w", pady=(0, 6))
        ttk.Button(tone_controls, text="▶ Phát tone 1 kHz để hiệu chuẩn", command=self.play_calibration_tone).pack(side="left")
        ttk.Button(tone_controls, text="■ Dừng tone", command=self.stop_playback).pack(side="left", padx=6)
        ttk.Label(tone_controls, text="SPL đã đo:").pack(side="left", padx=(12, 3))
        ttk.Entry(tone_controls, textvariable=self.sens_spl_var, width=7).pack(side="left")
        ttk.Label(tone_controls, text="dB SPL").pack(side="left", padx=4)
        ttk.Label(tone_controls, text="Mức tham chiếu độ nhạy:").pack(side="left", padx=(12, 3))
        ttk.Entry(tone_controls, textvariable=self.sens_reference_var, width=7).pack(side="left")
        ttk.Label(tone_controls, text="dBFS/Pa").pack(side="left", padx=4)

        checklist = ttk.LabelFrame(page, text="2. Xác nhận điều kiện trước khi thu", padding=7)
        checklist.pack(fill="x", pady=4)
        instructions = (
            "Đã đo SPL tại DUT: 94 ± 1 dB SPL; đã dừng tone hiệu chuẩn.",
            "DUT cách loa 1 m, góc 0°, bố trí trường tự do.",
            "Giữ nguyên input, gain, volume, DSP/AGC và vị trí trong cả ba lần thu.",
            "Đã xác nhận đủ 48 kHz / stereo; mỗi capture kéo dài 10 giây.",
        )
        for idx, instruction in enumerate(instructions):
            ttk.Checkbutton(checklist, text=instruction, variable=self.sens_check_vars[idx], command=self._update_sensitivity_controls).pack(anchor="w", pady=1)

        capture = ttk.LabelFrame(page, text="3. Thu và tính độ nhạy", padding=8)
        capture.pack(fill="x", pady=4)
        self.sens_run_button = ttk.Button(capture, text="● Bắt đầu 3 lần thu", command=self.start_sensitivity_series)
        self.sens_run_button.pack(side="left")
        self.sens_stop_button = ttk.Button(capture, text="■ Dừng lượt hiện tại", command=self.stop_capture, state="disabled")
        self.sens_stop_button.pack(side="left", padx=6)
        ttk.Label(capture, textvariable=self.sens_progress_var, font=("TkDefaultFont", 11, "bold")).pack(side="left", padx=12)
        ttk.Label(capture, textvariable=self.timer_var, font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=5)
        ttk.Label(capture, textvariable=self.sens_status_var, wraplength=650).pack(side="left", padx=8)
        ttk.Label(page, text="Tính: S(dBFS/Pa) = Loutput(dBFS RMS) − 20 log10(p / 1 Pa). Ở 94 dB SPL, p xấp xỉ 1 Pa. PASS khi trung bình ba lần của mỗi kênh nằm trong ±3 dB quanh mức tham chiếu.", wraplength=950, foreground="#3f5f72").pack(anchor="w", pady=5)

        results = ttk.LabelFrame(page, text="4. Kết quả và evidence", padding=6)
        results.pack(fill="both", expand=True, pady=4)
        self.sens_result_text = tk.Text(results, height=8, wrap="word", state="disabled", font=("TkFixedFont", 9), padx=6, pady=6)
        self.sens_result_text.pack(fill="both", expand=True)
        self.save_sensitivity_button = ttk.Button(page, text="Lưu báo cáo MIC-004 JSON", command=self.save_sensitivity_report, state="disabled")
        self.save_sensitivity_button.pack(anchor="w", pady=(3, 0))
        ttk.Label(page, text="Lưu ý: USB hiện cung cấp hai kênh đã qua DSP; phép đo này phản ánh độ nhạy của luồng output theo cấu hình hiện tại, không phải sensitivity raw của từng capsule.", wraplength=950, foreground="#9b6515").pack(anchor="w", pady=(4, 0))

        log_frame = ttk.LabelFrame(page, text="Log MIC-004", padding=5)
        log_frame.pack(fill="x", pady=(5, 0))
        self.sens_log_text = tk.Text(log_frame, height=3, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.sens_log_text.pack(fill="x")

    def _build_frequency_tab(self, page):
        scroll_area = ttk.Frame(page)
        scroll_area.pack(fill="both", expand=True)
        scroll_canvas = tk.Canvas(scroll_area, highlightthickness=0)
        scroll_bar = ttk.Scrollbar(scroll_area, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scroll_bar.set)
        scroll_canvas.pack(side="left", fill="both", expand=True)
        scroll_bar.pack(side="right", fill="y")
        content = ttk.Frame(scroll_canvas)
        content_window = scroll_canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda event: scroll_canvas.itemconfigure(content_window, width=event.width))
        page = content
        self._section(page, "MIC-005 — Frequency Response Measurement", "Tham chiếu IEC 60268-4 – Frequency response. Phát logarithmic chirp 100 Hz–16 kHz, hiệu chuẩn mức 94 dB SPL tại 1 kHz, thu ba lượt và so sánh đáp tuyến trung bình từng kênh với đường chuẩn.")
        route = ttk.LabelFrame(page, text="Audio route dùng chung", padding=7)
        route.pack(fill="x", pady=3)
        ttk.Label(route, text="Input HK MIC").grid(row=0, column=0, sticky="w")
        self.freq_source_combo = ttk.Combobox(route, textvariable=self.source_var, state="readonly", width=52)
        self.freq_source_combo.grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(route, text="Làm mới", command=self.refresh_devices).grid(row=0, column=2)
        ttk.Label(route, text="Output loa").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.freq_sink_combo = ttk.Combobox(route, textvariable=self.sink_var, state="readonly")
        self.freq_sink_combo.grid(row=1, column=1, columnspan=2, sticky="ew", padx=5, pady=(4, 0))
        route.columnconfigure(1, weight=1)

        setup = ttk.LabelFrame(page, text="1. Setup, hiệu chuẩn và đường chuẩn", padding=7)
        setup.pack(fill="x", pady=3)
        ttk.Label(setup, text="Thiết bị: calibrated speaker, reference microphone, audio interface/REW/ARTA. Cố định vị trí và hướng DUT; giữ gain/DSP không đổi.", wraplength=940).pack(anchor="w")
        controls = ttk.Frame(setup)
        controls.pack(fill="x", pady=(5, 4))
        ttk.Button(controls, text="▶ Phát tone 1 kHz hiệu chuẩn", command=self.play_calibration_tone).pack(side="left")
        ttk.Button(controls, text="■ Dừng tone", command=self.stop_playback).pack(side="left", padx=5)
        ttk.Label(controls, text="SPL tại 1 kHz:").pack(side="left", padx=(10, 3))
        ttk.Entry(controls, textvariable=self.frequency_spl_var, width=7).pack(side="left")
        ttk.Label(controls, text="dB SPL; mục tiêu 94 ± 1").pack(side="left", padx=4)
        ttk.Label(setup, text="Đường chuẩn CSV (cột frequency_hz,reference_db; bao phủ 100 Hz–16 kHz):").pack(anchor="w", pady=(4, 2))
        baseline_row = ttk.Frame(setup)
        baseline_row.pack(fill="x")
        ttk.Entry(baseline_row, textvariable=self.frequency_reference_var).pack(side="left", fill="x", expand=True)
        ttk.Button(baseline_row, text="Chọn CSV…", command=self.choose_frequency_reference).pack(side="left", padx=5)
        self.create_frequency_reference_button = ttk.Button(
            setup,
            text="Tạo CSV đường chuẩn từ kết quả đo hiện tại…",
            command=self.create_frequency_reference_csv,
            state="disabled",
        )
        self.create_frequency_reference_button.pack(anchor="w", pady=(5, 0))
        ttk.Label(setup, text="Không có đường chuẩn: ứng dụng vẫn vẽ đáp tuyến tương đối 1 kHz nhưng không kết luận PASS/FAIL.", foreground="#9b6515").pack(anchor="w", pady=(4, 0))

        checklist = ttk.LabelFrame(page, text="2. Xác nhận điều kiện đo", padding=6)
        checklist.pack(fill="x", pady=3)
        checks = (
            "Đã hiệu chuẩn loa tại DUT: 94 ± 1 dB SPL ở 1 kHz.",
            "DUT và loa được cố định trong môi trường đo; có reference mic để hiệu chuẩn fixture.",
            "Input/output, vị trí, gain và DSP giữ nguyên trong cả ba lượt.",
            "Đã chọn đường chuẩn CSV phù hợp, hoặc xác nhận sẽ chỉ xem dữ liệu và không kết luận PASS/FAIL.",
        )
        for idx, text in enumerate(checks):
            ttk.Checkbutton(checklist, text=text, variable=self.frequency_check_vars[idx], command=self._update_frequency_controls).pack(anchor="w", pady=1)

        capture = ttk.LabelFrame(page, text="3. Phát chirp và thu ba lần", padding=6)
        capture.pack(fill="x", pady=3)
        self.frequency_run_button = ttk.Button(capture, text="● Bắt đầu 3 lần thu", command=self.start_frequency_series)
        self.frequency_run_button.pack(side="left")
        self.frequency_stop_button = ttk.Button(capture, text="■ Dừng lượt", command=self.stop_capture, state="disabled")
        self.frequency_stop_button.pack(side="left", padx=5)
        ttk.Label(capture, textvariable=self.frequency_progress_var, font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=8)
        ttk.Label(capture, textvariable=self.timer_var, font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=5)
        ttk.Label(capture, textvariable=self.frequency_status_var, wraplength=500).pack(side="left", padx=5)

        graph_frame = ttk.LabelFrame(page, text="4. Đáp tuyến trung bình (chuẩn hóa tại 1 kHz)", padding=5)
        graph_frame.pack(fill="both", expand=True, pady=3)
        self.frequency_plot = tk.Canvas(graph_frame, height=210, background="white", highlightthickness=1, highlightbackground="#b7c4ca")
        self.frequency_plot.pack(fill="both", expand=True)
        self.frequency_plot.bind("<Configure>", lambda _event: self._draw_frequency_plot())
        self.frequency_result_text = tk.Text(page, height=5, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.frequency_result_text.pack(fill="x", pady=(2, 3))
        self.save_frequency_button = ttk.Button(page, text="Lưu báo cáo MIC-005 JSON", command=self.save_frequency_report, state="disabled")
        self.save_frequency_button.pack(anchor="w")
        ttk.Label(page, text="Tiêu chí: 300 Hz–8 kHz trong ±3 dB so với đường chuẩn; 100 Hz–16 kHz không suy giảm quá 6 dB. USB output là tín hiệu đã qua DSP.", foreground="#9b6515", wraplength=950).pack(anchor="w", pady=(3, 0))
        log_frame = ttk.LabelFrame(page, text="Log MIC-005", padding=4)
        log_frame.pack(fill="x", pady=(3, 0))
        self.frequency_log_text = tk.Text(log_frame, height=2, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.frequency_log_text.pack(fill="x")

    def _update_frequency_controls(self):
        if not hasattr(self, "frequency_run_button"):
            return
        self._sync_tab_states()
        try:
            spl = float(self.frequency_spl_var.get())
            valid_spl = 93.0 <= spl <= 95.0
        except ValueError:
            valid_spl = False
        ready = all(var.get() for var in self.frequency_check_vars) and valid_spl
        ready = ready and bool(self.source_var.get()) and bool(self.sink_var.get())
        self.frequency_run_button.configure(state="normal" if ready and not self.record_kind and not self.frequency_active else "disabled")

    def _sync_tab_states(self):
        if not hasattr(self, "notebook") or not hasattr(self, "frequency_run_button") or not hasattr(self, "sens_run_button") or not hasattr(self, "thd_capture_buttons") or not hasattr(self, "self_noise_capture_button"):
            return
        if self.record_kind in ("signal", "noise"):
            disabled = {1, 2, 3, 4}
        elif self.record_kind == "sensitivity" or self.sensitivity_active:
            disabled = {0, 2, 3, 4}
        elif self.record_kind == "frequency" or self.frequency_active:
            disabled = {0, 1, 3, 4}
        elif self.record_kind == "thd" or self.thd_active:
            disabled = {0, 1, 2, 4}
        elif self.record_kind == "self_noise" or self.self_noise_active:
            disabled = {0, 1, 2, 3}
        else:
            disabled = set()
        for index in range(4):
            self.notebook.tab(index, state="disabled" if index in disabled else "normal")
        self.notebook.tab(4, state="disabled" if 4 in disabled else "normal")

    def _update_self_noise_controls(self):
        if not hasattr(self, "self_noise_capture_button"):
            return
        self._sync_tab_states()
        if len(self.self_noise_paths) == SELF_NOISE_REPEATS:
            self._calculate_self_noise_report()
        try:
            ambient = float(self.self_noise_ambient_var.get())
            reference = float(self.self_noise_reference_var.get())
            sensitivities = [float(variable.get()) for variable in self.self_noise_sensitivity_vars]
            values_valid = math.isfinite(ambient) and ambient >= 0 and math.isfinite(reference) and all(math.isfinite(value) for value in sensitivities)
        except ValueError:
            values_valid = False
        setup_ready = all(variable.get() for variable in self.self_noise_setup_vars)
        repeat_index = len(self.self_noise_paths)
        ready = values_valid and setup_ready
        ready = ready and bool(self.source_var.get()) and repeat_index < SELF_NOISE_REPEATS
        self.self_noise_capture_button.configure(state="normal" if ready and not self.record_kind and repeat_index < SELF_NOISE_REPEATS else "disabled")

    def _build_self_noise_tab(self, page):
        scroll_area = ttk.Frame(page)
        scroll_area.pack(fill="both", expand=True)
        canvas = tk.Canvas(scroll_area, highlightthickness=0)
        scrollbar = ttk.Scrollbar(scroll_area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        content = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window_id, width=event.width))

        self._section(content, "MIC-006 — Self-noise Measurement", "Đo nhiễu đầu ra của microphone trong phòng yên tĩnh. Thu ba lượt, mỗi lượt 60 giây, không phát tone hoặc bật nguồn âm bên ngoài.")
        route = ttk.LabelFrame(content, text="Audio route", padding=6)
        route.pack(fill="x", pady=3)
        ttk.Label(route, text="Input HK MIC").grid(row=0, column=0, sticky="w")
        self.self_noise_source_combo = ttk.Combobox(route, textvariable=self.source_var, state="readonly", width=55)
        self.self_noise_source_combo.grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(route, text="Làm mới", command=self.refresh_devices).grid(row=0, column=2)
        route.columnconfigure(1, weight=1)

        setup = ttk.LabelFrame(content, text="1. Điều kiện và hiệu chuẩn", padding=6)
        setup.pack(fill="x", pady=3)
        ttk.Label(setup, text="Thiết bị: acoustic test chamber, sound level meter đã hiệu chuẩn và máy phân tích âm thanh.", wraplength=930).pack(anchor="w")
        for text, variable in zip((
            "Phòng đo đã xác nhận ambient noise ≤20 dBA bằng sound level meter.",
            "Đã loại trừ nguồn âm bên ngoài; DUT, gain, DSP/AGC và vị trí được giữ cố định.",
            "Độ nhạy từng kênh đã lấy từ kết quả MIC-004 đã hiệu chuẩn cho DUT này.",
        ), self.self_noise_setup_vars):
            check = ttk.Checkbutton(setup, text=text, variable=variable, command=self._update_self_noise_controls)
            check.pack(anchor="w", pady=1)
            self.self_noise_setup_checks.append(check)

        calibration = ttk.Frame(setup)
        calibration.pack(fill="x", pady=(4, 0))
        ttk.Label(calibration, text="Ambient đo được (dBA)").grid(row=0, column=0, sticky="w")
        ambient_entry = ttk.Entry(calibration, textvariable=self.self_noise_ambient_var, width=9)
        ambient_entry.grid(row=0, column=1, sticky="w", padx=4)
        self.self_noise_setup_entries.append(ambient_entry)
        ttk.Label(calibration, text="SPL tín hiệu tham chiếu (dB SPL)").grid(row=0, column=2, sticky="w", padx=(12, 0))
        reference_entry = ttk.Entry(calibration, textvariable=self.self_noise_reference_var, width=9)
        reference_entry.grid(row=0, column=3, sticky="w", padx=4)
        self.self_noise_setup_entries.append(reference_entry)
        self.self_noise_import_button = ttk.Button(calibration, text="Nạp độ nhạy từ MIC-004 JSON…", command=self.load_self_noise_sensitivity)
        self.self_noise_import_button.grid(row=0, column=4, sticky="w", padx=(10, 0))
        for channel in range(CHANNELS):
            ttk.Label(calibration, text=f"CH{channel + 1} sensitivity (dBFS/Pa)").grid(row=1, column=channel * 2, sticky="w", pady=(5, 0))
            sensitivity_entry = ttk.Entry(calibration, textvariable=self.self_noise_sensitivity_vars[channel], width=9)
            sensitivity_entry.grid(row=1, column=channel * 2 + 1, sticky="w", padx=4, pady=(5, 0))
            self.self_noise_setup_entries.append(sensitivity_entry)
        ttk.Label(setup, text="Độ nhạy phải là giá trị trung bình MIC-004 của đúng DUT; nếu nhập tay, đối chiếu báo cáo đã lưu. 94 dB SPL là mức tín hiệu tham chiếu MIC-007; độ nhạy 1 kHz chỉ cho phép ước tính mức nhiễu tương đương.", foreground="#9b6515", wraplength=940).pack(anchor="w", pady=(4, 0))

        capture = ttk.LabelFrame(content, text="2. Thu nhiễu — ba lượt liên tiếp, mỗi lượt 60 giây", padding=6)
        capture.pack(fill="x", pady=3)
        for index, status_var in enumerate(self.self_noise_repeat_status_vars):
            ttk.Label(capture, text=f"Lượt {index + 1}").grid(row=index, column=0, sticky="w", padx=4, pady=3)
            ttk.Label(capture, textvariable=status_var, wraplength=690).grid(row=index, column=1, sticky="w", padx=6, pady=3)
        self.self_noise_capture_button = ttk.Button(capture, text="Bắt đầu thu lượt kế tiếp (60 giây)", command=self.start_self_noise_capture, state="disabled")
        self.self_noise_capture_button.grid(row=3, column=0, sticky="w", pady=(5, 0))
        self.self_noise_stop_button = ttk.Button(capture, text="■ Dừng capture", command=self.stop_capture, state="disabled")
        self.self_noise_stop_button.grid(row=3, column=1, sticky="w", pady=(5, 0))
        self.self_noise_reset_button = ttk.Button(capture, text="Làm lại MIC-006", command=self.reset_self_noise_series)
        self.self_noise_reset_button.grid(row=3, column=2, sticky="w", padx=8, pady=(5, 0))
        ttk.Label(capture, textvariable=self.timer_var, font=("TkDefaultFont", 10, "bold")).grid(row=4, column=0, columnspan=2, sticky="w", pady=4)
        self.self_noise_review_check = ttk.Checkbutton(content, text="Đã nghe lại ba WAV; không có click, pop hoặc nhiễu bất thường.", variable=self.self_noise_review_var, command=self._update_self_noise_controls)
        self.self_noise_review_check.pack(anchor="w", pady=3)
        ttk.Label(content, text="Quy đổi ước tính: Lnoise,eq(A) = Lnoise,dBFS(A) − sensitivity(dBFS/Pa) + 94; SNR ≈ SPL tham chiếu − Lnoise,eq(A). Đầu ra số chứa cả nhiễu tự thân và ambient còn lại; phép đo không tách riêng hai thành phần. Không phát tone/loa trong suốt capture.", foreground="#9b6515", wraplength=940).pack(anchor="w", pady=3)

        results = ttk.LabelFrame(content, text="3. Kết quả từng kênh", padding=5)
        results.pack(fill="both", expand=True, pady=3)
        self.self_noise_result_text = tk.Text(results, height=9, wrap="word", state="disabled", font=("TkFixedFont", 9), padx=6, pady=6)
        self.self_noise_result_text.pack(fill="both", expand=True)
        self.self_noise_save_button = ttk.Button(content, text="Lưu báo cáo MIC-006 JSON", command=self.save_self_noise_report, state="disabled")
        self.self_noise_save_button.pack(anchor="w", pady=2)
        ttk.Label(content, textvariable=self.self_noise_status_var, wraplength=940).pack(anchor="w", pady=3)
        log_frame = ttk.LabelFrame(content, text="Log MIC-006", padding=4)
        log_frame.pack(fill="x", pady=(2, 0))
        self.self_noise_log_text = tk.Text(log_frame, height=2, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.self_noise_log_text.pack(fill="x")

    def load_self_noise_sensitivity(self):
        selected = filedialog.askopenfilename(
            title="Chọn báo cáo MIC-004 của DUT này",
            initialdir=str(Path.home()),
            filetypes=(("Báo cáo JSON", "*.json"), ("Tất cả tệp", "*")),
        )
        if not selected:
            return
        try:
            report = json.loads(Path(selected).read_text(encoding="utf-8"))
            if report.get("test_id") != SENSITIVITY_ID or len(report.get("channels", [])) != CHANNELS:
                raise ValueError("Tệp không phải báo cáo MIC-004 stereo hợp lệ.")
            if report.get("serial") and self.serial_var.get().strip() and report["serial"] != self.serial_var.get().strip():
                raise ValueError("Serial trong báo cáo MIC-004 không khớp DUT đang đo.")
            for index, channel in enumerate(report["channels"]):
                value = float(channel["average_sensitivity_dbfs_per_pa"])
                if not math.isfinite(value):
                    raise ValueError("Báo cáo chứa độ nhạy không hợp lệ.")
                self.self_noise_sensitivity_vars[index].set(f"{value:.3f}")
            self.self_noise_setup_vars[2].set(True)
            self.self_noise_sensitivity_source = selected
            self._log_self_noise(f"Đã nạp sensitivity từ {selected}")
        except Exception as exc:
            messagebox.showerror("Không nạp được MIC-004", str(exc))

    def _log_self_noise(self, message: str):
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        self.self_noise_log_text.configure(state="normal")
        self.self_noise_log_text.insert("end", f"{stamp}  {message}\n")
        self.self_noise_log_text.see("end")
        self.self_noise_log_text.configure(state="disabled")

    def start_self_noise_capture(self):
        if self.record_kind or len(self.self_noise_paths) >= SELF_NOISE_REPEATS:
            return
        self.self_noise_active = True
        if not self.self_noise_paths:
            self._set_self_noise_setup_editable(False)
        index = len(self.self_noise_paths)
        self.self_noise_repeat_status_vars[index].set("Đang thu 60 giây…")
        self.self_noise_status_var.set(f"Đang thu lượt {index + 1}/{SELF_NOISE_REPEATS}; đảm bảo phòng yên tĩnh và không có nguồn phát.")
        self._log_self_noise(f"Bắt đầu capture lượt {index + 1}/{SELF_NOISE_REPEATS}.")
        self.start_capture("self_noise")

    def reset_self_noise_series(self):
        if self.record_kind:
            messagebox.showwarning("Đang thu", "Dừng capture trước khi làm lại MIC-006.")
            return
        if self.self_noise_paths and not messagebox.askyesno("Làm lại MIC-006", "Bắt đầu ba lượt đo MIC-006 mới? WAV cũ sẽ được giữ nguyên."):
            return
        self.self_noise_paths = []
        self.self_noise_report_data = None
        self.self_noise_analysis_cache = None
        self.self_noise_sensitivity_source = "Nhập thủ công"
        self.self_noise_active = False
        self.self_noise_review_var.set(False)
        self.self_noise_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for variable in self.self_noise_repeat_status_vars:
            variable.set("Chưa thu")
        self.self_noise_status_var.set("Chưa bắt đầu MIC-006")
        self.self_noise_result_text.configure(state="normal")
        self.self_noise_result_text.delete("1.0", "end")
        self.self_noise_result_text.configure(state="disabled")
        self.self_noise_save_button.configure(state="disabled")
        self.self_noise_source_combo.configure(state="readonly")
        self._set_self_noise_setup_editable(True)
        self._update_self_noise_controls()

    def _set_self_noise_setup_editable(self, editable: bool):
        state = "normal" if editable else "disabled"
        for widget in self.self_noise_setup_checks + self.self_noise_setup_entries:
            widget.configure(state=state)
        self.self_noise_import_button.configure(state=state)

    def _finish_self_noise_capture(self, path: Path):
        self.self_noise_paths.append(path)
        self.self_noise_source_combo.configure(state="disabled")
        index = len(self.self_noise_paths) - 1
        self.self_noise_repeat_status_vars[index].set(f"Đã lưu {path}")
        self._log_self_noise(f"Đã lưu lượt {index + 1}: {path}")
        if len(self.self_noise_paths) == SELF_NOISE_REPEATS:
            self.self_noise_active = False
            self._calculate_self_noise_report()
        self._update_self_noise_controls()

    def _calculate_self_noise_report(self):
        try:
            sensitivities = [float(variable.get()) for variable in self.self_noise_sensitivity_vars]
            ambient = float(self.self_noise_ambient_var.get())
            reference_spl = float(self.self_noise_reference_var.get())
            report = self_noise_report(
                self.self_noise_paths,
                ambient,
                sensitivities,
                reference_spl,
                self.self_noise_review_var.get(),
                self.self_noise_analysis_cache,
            )
            self.self_noise_analysis_cache = report.pop("_analysis_cache")
            report.update({
                "dut": self.dut_var.get().strip(),
                "serial": self.serial_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "input_source": self.self_noise_source_used or self.source_var.get(),
                "sensitivity_source": self.self_noise_sensitivity_source,
                "recorded_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                "wav_files": [str(path) for path in self.self_noise_paths],
            })
            self.self_noise_report_data = report
            lines = [f"MIC-006 verdict: {report['verdict']}", f"Ambient: {ambient:.2f} dBA (limit ≤{SELF_NOISE_AMBIENT_LIMIT_DBA:.0f} dBA)", f"SNR reference: {reference_spl:.2f} dB SPL; acceptance ≥{SELF_NOISE_SNR_LIMIT_DBA:.0f} dBA", "", "Kênh   Noise dBFS   Noise dBFS(A)   Eq. noise dB SPL(A)   SNR ước tính   Đánh giá"]
            for channel in report["channels"]:
                verdict = "PASS" if channel["pass"] and report["environment_pass"] else "FAIL"
                lines.append(f"CH{channel['channel']}   {channel['rms_noise_dbfs']:.2f}   {channel['a_weighted_noise_dbfs']:.2f}   {channel['estimated_equivalent_noise_db_spl_a']:.2f}   {channel['estimated_snr_dba']:.2f} dBA   {verdict}")
                lines.append("      Lượt RMS dBFS(A): " + " / ".join(f"{repeat['a_weighted_rms_dbfs']:.2f}" for repeat in channel["repeats"]))
            lines.extend(["", "Giá trị SPL tương đương/SNR là ước tính từ MIC-004; capture gồm self-noise và ambient còn lại.", "WAV:", *[f"- {path}" for path in self.self_noise_paths]])
            self.self_noise_result_text.configure(state="normal")
            self.self_noise_result_text.delete("1.0", "end")
            self.self_noise_result_text.insert("1.0", "\n".join(lines))
            self.self_noise_result_text.configure(state="disabled")
            self.self_noise_status_var.set(f"Hoàn tất MIC-006: {report['verdict']}")
            self.self_noise_save_button.configure(state="normal")
            self._log_self_noise(f"Kết quả: {report['verdict']}")
        except Exception as exc:
            self.self_noise_report_data = None
            self.self_noise_status_var.set("Không tính được kết quả; kiểm tra MIC-004 sensitivity và WAV.")
            self.self_noise_result_text.configure(state="normal")
            self.self_noise_result_text.delete("1.0", "end")
            self.self_noise_result_text.insert("1.0", f"Lỗi tính MIC-006: {exc}")
            self.self_noise_result_text.configure(state="disabled")
            self.self_noise_save_button.configure(state="disabled")
            self._log_self_noise(f"Lỗi phân tích: {exc}")

    def save_self_noise_report(self):
        if not self.self_noise_report_data:
            return
        out_dir = Path(self.output_dir_var.get()).expanduser()
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
        path = out_dir / f"MIC-006_{serial}_{self.self_noise_stamp}_result.json"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.self_noise_report_data, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log_self_noise(f"Đã lưu báo cáo: {path}")
            messagebox.showinfo("Đã lưu báo cáo", str(path))
        except Exception as exc:
            messagebox.showerror("Không lưu được báo cáo", str(exc))

    def _update_thd_controls(self):
        if not hasattr(self, "thd_capture_buttons"):
            return
        self._sync_tab_states()
        setup_ready = all(variable.get() for variable in self.thd_setup_vars)
        earlier_levels_ready = True
        for level in THD_LEVELS:
            try:
                measured = float(self.thd_spl_vars[level].get())
                valid_spl = abs(measured - level) <= 1.0
            except ValueError:
                valid_spl = False
            ready = setup_ready and earlier_levels_ready and valid_spl and self.thd_confirm_vars[level].get()
            ready = ready and bool(self.source_var.get()) and bool(self.sink_var.get())
            self.thd_capture_buttons[level].configure(state="normal" if ready and not self.record_kind else "disabled")
            earlier_levels_ready = earlier_levels_ready and level in self.thd_results

    def _invalidate_thd_from(self, level: int):
        index = THD_LEVELS.index(level)
        for changed_level in THD_LEVELS[index:]:
            if changed_level in self.thd_results:
                self.thd_results.pop(changed_level)
                self.thd_status_vars[changed_level].set("Cần đo lại")
        self.thd_report_data = None
        self.thd_save_button.configure(state="disabled")

    def _log_thd(self, message: str):
        if not hasattr(self, "thd_log_text"):
            return
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        self.thd_log_text.configure(state="normal")
        self.thd_log_text.insert("end", f"{stamp}  {message}\n")
        self.thd_log_text.see("end")
        self.thd_log_text.configure(state="disabled")

    def start_thd_capture(self, level: int):
        if self.record_kind:
            return
        if not all(variable.get() for variable in self.thd_setup_vars):
            messagebox.showwarning("Chưa đủ setup", "Hoàn tất checklist MIC-008 trước khi thu.")
            return
        if level not in THD_LEVELS or not self.thd_confirm_vars[level].get():
            messagebox.showwarning("Chưa xác nhận SPL", "Đo SPL thực tế ở vị trí DUT rồi xác nhận mức tương ứng.")
            return
        try:
            measured_spl = float(self.thd_spl_vars[level].get())
            if abs(measured_spl - level) > 1.0:
                raise ValueError(f"Mức thực tế phải nằm trong {level} ±1 dB SPL.")
        except ValueError as exc:
            messagebox.showerror("SPL chưa hợp lệ", str(exc))
            return
        previous = THD_LEVELS[:THD_LEVELS.index(level)]
        if any(value not in self.thd_results for value in previous):
            messagebox.showwarning("Đo theo thứ tự", "Hoàn tất mức SPL thấp hơn trước.")
            return
        if not self.source_var.get() or not self.sink_var.get():
            messagebox.showerror("Chưa chọn audio route", "Chọn input HK MIC và output loa.")
            return
        self.stop_playback()
        # Retaking a level invalidates it and higher levels; old WAV evidence remains on disk.
        self._invalidate_thd_from(level)
        if level == THD_LEVELS[0]:
            self.thd_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.thd_results = {}
            for test_level in THD_LEVELS:
                self.thd_status_vars[test_level].set("Chưa thu")
            self.thd_result_text.configure(state="normal")
            self.thd_result_text.delete("1.0", "end")
            self.thd_result_text.configure(state="disabled")
            self.thd_save_button.configure(state="disabled")
        self._update_thd_results()
        self.thd_active = True
        self.thd_active_level = level
        self.thd_status_var.set(f"Đang thu mức {level} dB SPL; phát sine 1 kHz trong {CAPTURE_SECONDS} giây.")
        self.thd_status_vars[level].set("Đang thu…")
        self._log_thd(f"Bắt đầu mức nominal {level} dB SPL; meter ghi nhận {measured_spl:.2f} dB SPL.")
        self.start_capture("thd")

    def _finish_thd_capture(self, path: Path, level: int):
        try:
            measured_spl = float(self.thd_spl_vars[level].get())
            report = thd_report(path, measured_spl, level)
            report.update({
                "dut": self.dut_var.get().strip(),
                "serial": self.serial_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "input_source": self.source_var.get(),
                "output_sink": self.sink_var.get(),
                "wav_file": str(path),
            })
            self.thd_results[level] = report
            for channel in report["channels"]:
                if channel["hard_clip_detected"]:
                    status = "CLIPPING"
                elif channel["thd_percent"] is None:
                    status = "Không tìm thấy tone 1 kHz"
                else:
                    status = f"THD CH{channel['channel']}={channel['thd_percent']:.3f}%"
                if channel["pass_thd"] is not None:
                    status += f" · {'PASS' if channel['pass_thd'] else 'FAIL'}"
                self.thd_status_vars[level].set(status)
            self._log_thd(f"Mức {level}: THD CH1/CH2 = " + "/".join(f"{channel['thd_percent']:.3f}%" if channel["thd_percent"] is not None else "n/a" for channel in report["channels"]) + "; hard clipping=" + "/".join(f"{channel['hard_clipped_sample_percent']:.6f}%" for channel in report["channels"]))
            if level == THD_LEVELS[-1]:
                self.thd_active = False
                self.thd_active_level = None
            self._update_thd_results()
        except Exception as exc:
            self.thd_active = False
            self.thd_active_level = None
            self.thd_status_vars[level].set(f"Lỗi phân tích: {exc}")
            self.thd_status_var.set("Không phân tích được capture này")
            self._log_thd(f"Lỗi phân tích mức {level}: {exc}")
            messagebox.showerror("Lỗi phân tích THD", str(exc))
        self._update_thd_controls()

    def _update_thd_results(self):
        complete = all(level in self.thd_results for level in THD_LEVELS)
        all_pass = complete and all(channel["pass"] for level in THD_LEVELS for channel in self.thd_results[level]["channels"])
        self.thd_report_data = None
        if complete:
            self.thd_report_data = {
                "test_id": THD_ID,
                "recorded_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                "criteria": {"thd_percent_max_at_94_db_spl": 1.0, "thd_percent_max_at_104_db_spl": 3.0, "clipping_allowed": False},
                "levels": {str(level): self.thd_results[level] for level in THD_LEVELS},
                "verdict": "PASS" if all_pass else "FAIL",
                "limitations": [
                    "Measured THD includes the acoustic source, room, and module DSP; low-distortion source and fixed DSP settings are required.",
                    "Results describe the two processed USB output channels, not individual raw microphone capsules.",
                ],
            }
            self.thd_status_var.set(f"Hoàn tất MIC-008: {self.thd_report_data['verdict']}")
            self.thd_save_button.configure(state="normal")
        else:
            self.thd_status_var.set(f"Đã thu {len(self.thd_results)} / {len(THD_LEVELS)} mức SPL.")
            self.thd_save_button.configure(state="disabled")
        lines = ["Mức SPL    CH1 THD    CH2 THD    Clipping    Đánh giá"]
        for level in THD_LEVELS:
            if level not in self.thd_results:
                lines.append(f"{level} dB SPL    Chưa đo")
                continue
            report = self.thd_results[level]
            first, second = report["channels"]
            thd1 = "n/a" if first["thd_percent"] is None else f"{first['thd_percent']:.3f}%"
            thd2 = "n/a" if second["thd_percent"] is None else f"{second['thd_percent']:.3f}%"
            clip = "CÓ" if any(channel["hard_clip_detected"] for channel in report["channels"]) else "Không"
            lines.append(f"{level} dB SPL    {thd1}    {thd2}    {clip}    {'PASS' if all(ch['pass'] for ch in report['channels']) else 'FAIL'}")
        if complete:
            lines.extend(["", "PASS yêu cầu THD ≤1% tại 94 dB SPL, ≤3% tại 104 dB SPL và không clipping tại cả ba mức."])
        self.thd_result_text.configure(state="normal")
        self.thd_result_text.delete("1.0", "end")
        self.thd_result_text.insert("1.0", "\n".join(lines))
        self.thd_result_text.configure(state="disabled")

    def save_thd_report(self):
        if not self.thd_report_data:
            return
        out_dir = Path(self.output_dir_var.get()).expanduser()
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
        path = out_dir / f"MIC-008_{serial}_{self.thd_stamp}_result.json"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.thd_report_data, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log_thd(f"Đã lưu báo cáo: {path}")
            messagebox.showinfo("Đã lưu báo cáo", str(path))
        except Exception as exc:
            messagebox.showerror("Không lưu được báo cáo", str(exc))

    def choose_frequency_reference(self):
        selected = filedialog.askopenfilename(
            initialdir=str(Path(self.frequency_reference_var.get()).expanduser().parent) if self.frequency_reference_var.get() else str(Path.home()),
            filetypes=(("CSV đường chuẩn", "*.csv"), ("Tất cả tệp", "*")),
        )
        if selected:
            self.frequency_reference_csv = Path(selected)
            self.frequency_reference_var.set(selected)
            self._log_frequency(f"Đã chọn đường chuẩn: {selected}")

    def _write_chirp(self):
        pcm = np.round(self.chirp_samples * 32767.0).astype("<i2")
        stereo = np.column_stack((pcm, pcm)).tobytes()
        with wave.open(str(self.chirp_path), "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(stereo)

    def _log_frequency(self, message: str):
        if not hasattr(self, "frequency_log_text"):
            return
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        self.frequency_log_text.configure(state="normal")
        self.frequency_log_text.insert("end", f"{stamp}  {message}\n")
        self.frequency_log_text.see("end")
        self.frequency_log_text.configure(state="disabled")

    def start_frequency_series(self):
        if self.record_kind or self.frequency_active:
            return
        if not all(var.get() for var in self.frequency_check_vars):
            messagebox.showwarning("Chưa đủ điều kiện", "Xác nhận đủ checklist MIC-005 trước khi đo.")
            return
        try:
            spl = float(self.frequency_spl_var.get())
            if not 93.0 <= spl <= 95.0:
                raise ValueError("SPL tại 1 kHz phải nằm trong 94 ± 1 dB.")
        except ValueError as exc:
            messagebox.showerror("SPL chưa hợp lệ", str(exc))
            return
        if self.frequency_reference_var.get().strip():
            self.frequency_reference_csv = Path(self.frequency_reference_var.get()).expanduser()
            if not self.frequency_reference_csv.is_file():
                messagebox.showerror("Không tìm thấy đường chuẩn", str(self.frequency_reference_csv))
                return
        else:
            self.frequency_reference_csv = None
        if not self.source_var.get() or not self.sink_var.get():
            messagebox.showerror("Chưa chọn audio route", "Chọn input HK MIC và output loa.")
            return
        self.stop_playback()
        self.frequency_paths = []
        self.frequency_report_data = None
        self.frequency_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.frequency_repeat_index = 1
        self.frequency_active = True
        self.frequency_progress_var.set(f"0 / {FREQUENCY_REPEATS} lượt")
        self.frequency_status_var.set("Đang chuẩn bị lượt 1…")
        self.frequency_result_text.configure(state="normal")
        self.frequency_result_text.delete("1.0", "end")
        self.frequency_result_text.configure(state="disabled")
        self.save_frequency_button.configure(state="disabled")
        self.create_frequency_reference_button.configure(state="disabled")
        self.frequency_plot.delete("all")
        self._log_frequency("Bắt đầu MIC-005: chirp 100 Hz–16 kHz; ba lần thu stereo.")
        self._start_frequency_repeat()

    def _start_frequency_repeat(self):
        if not self.frequency_active:
            return
        self.frequency_status_var.set(f"Đang thu lượt {self.frequency_repeat_index}/{FREQUENCY_REPEATS}…")
        self.start_capture("frequency")

    def _finish_frequency_repeat(self, path: Path):
        self.frequency_paths.append(path)
        completed = len(self.frequency_paths)
        self.frequency_progress_var.set(f"{completed} / {FREQUENCY_REPEATS} lượt")
        self._log_frequency(f"Lượt {completed} đã lưu: {path.name}")
        if completed < FREQUENCY_REPEATS and self.frequency_active:
            self.frequency_repeat_index = completed + 1
            self.frequency_status_var.set(f"Đã xong lượt {completed}; chuẩn bị lượt {completed + 1}…")
            self.root.after(900, self._start_frequency_repeat)
        elif completed == FREQUENCY_REPEATS:
            self.frequency_active = False
            self.frequency_status_var.set("Đã thu đủ ba lượt; đang phân tích đáp tuyến.")
            self._calculate_frequency_and_display()
        else:
            self.frequency_status_var.set("Chuỗi đo đã dừng; dữ liệu chưa đủ ba lượt.")
        self._update_frequency_controls()

    def _calculate_frequency_and_display(self):
        try:
            self.frequency_report_data = frequency_response_report(self.frequency_paths, self.chirp_samples, self.frequency_reference_csv)
            report = self.frequency_report_data
            report.update({
                "dut": self.dut_var.get().strip(),
                "serial": self.serial_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "input_source": self.source_var.get(),
                "output_sink": self.sink_var.get(),
                "spl_at_1khz_db_spl": float(self.frequency_spl_var.get()),
                "recorded_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                "limitations": [
                    "Measured response includes the speaker, room, and USB DSP path unless corrected by the imported fixture/golden reference curve.",
                    "The USB device exposes two processed channels, not four independent raw capsule outputs.",
                ],
            })
            lines = [f"MIC-005 verdict: {report['verdict']}", "", "CH   300 Hz–8 kHz max |deviation|     100 Hz–16 kHz minimum deviation      Result"]
            for channel in report["channels"]:
                if channel["pass_300hz_8khz"] is None:
                    lines.append(f"CH{channel['channel']}   Chưa so sánh — cần đường chuẩn CSV")
                else:
                    strict_max = max(abs(value) for freq, value in zip(channel["frequency_hz"], channel["deviation_db"]) if FREQUENCY_STRICT_BAND[0] <= freq <= FREQUENCY_STRICT_BAND[1])
                    verdict = "PASS" if channel["pass_300hz_8khz"] and channel["pass_wideband_drop"] else "FAIL"
                    lines.append(f"CH{channel['channel']}   {strict_max:.2f} dB                         {channel['minimum_deviation_100hz_16khz_db']:.2f} dB                       {verdict}")
            lines.extend(["", "Đường màu: CH1 xanh, CH2 cam, đường chuẩn đen nét đứt nếu có.", *[f"WAV: {path}" for path in self.frequency_paths]])
            self.frequency_result_text.configure(state="normal")
            self.frequency_result_text.delete("1.0", "end")
            self.frequency_result_text.insert("1.0", "\n".join(lines))
            self.frequency_result_text.configure(state="disabled")
            self.save_frequency_button.configure(state="normal")
            self.create_frequency_reference_button.configure(state="normal")
            self._draw_frequency_plot()
            self.frequency_status_var.set(f"Hoàn tất MIC-005: {report['verdict']}")
            self._log_frequency(f"Phân tích xong: {report['verdict']}")
        except Exception as exc:
            self.frequency_report_data = None
            self.frequency_status_var.set("Không phân tích được")
            self.frequency_result_text.configure(state="normal")
            self.frequency_result_text.delete("1.0", "end")
            self.frequency_result_text.insert("1.0", f"Lỗi phân tích MIC-005: {exc}")
            self.frequency_result_text.configure(state="disabled")
            self._log_frequency(f"Lỗi phân tích: {exc}")

    def _draw_frequency_plot(self):
        if not hasattr(self, "frequency_plot"):
            return
        canvas = self.frequency_plot
        canvas.delete("all")
        width = max(canvas.winfo_width(), 400)
        height = max(canvas.winfo_height(), 160)
        left, right, top, bottom = 58, width - 18, 15, height - 35
        if right <= left or bottom <= top:
            return
        xmap = lambda f: left + (math.log10(f) - math.log10(FREQUENCY_MIN_HZ)) / math.log10(FREQUENCY_MAX_HZ / FREQUENCY_MIN_HZ) * (right - left)
        ymin, ymax = -18.0, 12.0
        ymap = lambda db: bottom - (max(ymin, min(ymax, db)) - ymin) / (ymax - ymin) * (bottom - top)
        for db in (-18, -12, -6, 0, 6, 12):
            y = ymap(db)
            canvas.create_line(left, y, right, y, fill="#e2e8eb")
            canvas.create_text(left - 8, y, text=str(db), anchor="e", fill="#536975")
        for freq in (100, 300, 1000, 3000, 8000, 16000):
            x = xmap(freq)
            canvas.create_line(x, top, x, bottom, fill="#eff2f4")
            label = f"{freq/1000:g}k" if freq >= 1000 else str(freq)
            canvas.create_text(x, bottom + 14, text=label, fill="#536975")
        canvas.create_rectangle(left, top, right, bottom, outline="#8798a1")
        canvas.create_text((left + right) / 2, height - 7, text="Tần số (Hz, log)", fill="#344d5c")
        if not self.frequency_report_data:
            return
        for channel, color in zip(self.frequency_report_data["channels"], ("#137c9b", "#c5682d")):
            points = []
            for freq, db in zip(channel["frequency_hz"], channel["measured_response_db_relative_1khz"]):
                points.extend((xmap(freq), ymap(db)))
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2)
        if self.frequency_report_data.get("reference_csv"):
            ref = self.frequency_report_data["channels"][0].get("reference_response_db_relative_1khz")
            if ref:
                points = []
                for freq, db in zip(self.frequency_report_data["channels"][0]["frequency_hz"], ref):
                    points.extend((xmap(freq), ymap(db)))
                canvas.create_line(*points, fill="#30363b", width=1, dash=(5, 3))

    def save_frequency_report(self):
        if not self.frequency_report_data:
            return
        out_dir = Path(self.output_dir_var.get()).expanduser()
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
        report_path = out_dir / f"MIC-005_{serial}_{self.frequency_stamp}_result.json"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(self.frequency_report_data, ensure_ascii=False, indent=2), encoding="utf-8")
            messagebox.showinfo("Đã lưu báo cáo", str(report_path))
            self._log_frequency(f"Đã lưu báo cáo: {report_path}")
        except Exception as exc:
            messagebox.showerror("Không lưu được báo cáo", str(exc))

    def _build_thd_tab(self, page):
        scroll_area = ttk.Frame(page)
        scroll_area.pack(fill="both", expand=True)
        scroll_canvas = tk.Canvas(scroll_area, highlightthickness=0)
        scroll_bar = ttk.Scrollbar(scroll_area, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scroll_bar.set)
        scroll_canvas.pack(side="left", fill="both", expand=True)
        scroll_bar.pack(side="right", fill="y")
        content = ttk.Frame(scroll_canvas)
        window_id = scroll_canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda event: scroll_canvas.itemconfigure(window_id, width=event.width))
        page = content
        self._section(page, "MIC-008 — Total Harmonic Distortion (THD)", "Đánh giá méo hài của microphone theo IEC 60268-4 – Acoustic behaviour. Phát sine 1 kHz, đo lần lượt tại 94, 104 và 114 dB SPL; ứng dụng tính THD riêng cho hai kênh USB.")

        routes = ttk.LabelFrame(page, text="Audio route", padding=6)
        routes.pack(fill="x", pady=3)
        ttk.Label(routes, text="Input HK MIC").grid(row=0, column=0, sticky="w")
        self.thd_source_combo = ttk.Combobox(routes, textvariable=self.source_var, state="readonly", width=55)
        self.thd_source_combo.grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(routes, text="Làm mới", command=self.refresh_devices).grid(row=0, column=2)
        ttk.Label(routes, text="Output loa").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.thd_sink_combo = ttk.Combobox(routes, textvariable=self.sink_var, state="readonly")
        self.thd_sink_combo.grid(row=1, column=1, columnspan=2, sticky="ew", padx=5, pady=(4, 0))
        routes.columnconfigure(1, weight=1)

        setup = ttk.LabelFrame(page, text="1. Thiết bị và điều kiện đo", padding=6)
        setup.pack(fill="x", pady=3)
        ttk.Label(setup, text="Thiết bị: nguồn âm học độ méo thấp, loa, sound level meter/reference microphone và audio analyzer.", wraplength=940).pack(anchor="w")
        ttk.Button(setup, text="▶ Phát sine 1 kHz để đặt SPL", command=self.play_calibration_tone).pack(anchor="w", pady=4)
        setup_text = (
            "Đã xác nhận loa/nguồn có độ méo thấp và sound level meter đã hiệu chuẩn.",
            "DUT, hướng, khoảng cách, input gain và DSP được cố định; chỉ thay đổi SPL âm học giữa các mức.",
            "Đã chọn đúng HK MIC và output loa; phép đo là trên hai kênh USB sau xử lý.",
        )
        for index, text in enumerate(setup_text):
            ttk.Checkbutton(setup, text=text, variable=self.thd_setup_vars[index], command=self._update_thd_controls).pack(anchor="w", pady=1)

        levels = ttk.LabelFrame(page, text="2. Đo theo thứ tự SPL — mỗi lượt thu 10 giây sine 1 kHz", padding=6)
        levels.pack(fill="x", pady=3)
        ttk.Label(levels, text="Mức mục tiêu", width=13).grid(row=0, column=0, sticky="w")
        ttk.Label(levels, text="SPL đo thực tế", width=18).grid(row=0, column=1, sticky="w")
        ttk.Label(levels, text="Xác nhận SPL", width=18).grid(row=0, column=2, sticky="w")
        ttk.Label(levels, text="Capture", width=15).grid(row=0, column=3, sticky="w")
        ttk.Label(levels, text="Trạng thái / THD", width=45).grid(row=0, column=4, sticky="w")
        self.thd_capture_buttons: dict[int, ttk.Button] = {}
        for row, level in enumerate(THD_LEVELS, start=1):
            limit = THD_LIMIT_PERCENT[level]
            limit_text = f"THD ≤ {limit:.0f}%" if limit is not None else "Chỉ yêu cầu không clipping"
            ttk.Label(levels, text=f"{level} dB SPL\n{limit_text}").grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(levels, textvariable=self.thd_spl_vars[level], width=8).grid(row=row, column=1, sticky="w", padx=3)
            ttk.Checkbutton(levels, text=f"Đã đo mức {level} dB", variable=self.thd_confirm_vars[level], command=self._update_thd_controls).grid(row=row, column=2, sticky="w")
            button = ttk.Button(levels, text=f"Thu {level} dB", command=lambda value=level: self.start_thd_capture(value), state="disabled")
            button.grid(row=row, column=3, sticky="w", padx=3)
            self.thd_capture_buttons[level] = button
            ttk.Label(levels, textvariable=self.thd_status_vars[level], wraplength=380).grid(row=row, column=4, sticky="w", padx=4)
        self.thd_stop_button = ttk.Button(levels, text="■ Dừng capture", command=self.stop_capture, state="disabled")
        self.thd_stop_button.grid(row=4, column=3, sticky="w", pady=(5, 0))
        ttk.Label(levels, textvariable=self.timer_var, font=("TkDefaultFont", 10, "bold")).grid(row=4, column=0, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Label(page, text="Đặt từng SPL bằng meter tại vị trí DUT. 114 dB SPL thấp hơn AOP công bố 120 dB SPL; dừng phép đo nếu nguồn/thiết bị hoạt động bất thường.", foreground="#9b6515", wraplength=950).pack(anchor="w", pady=4)

        results = ttk.LabelFrame(page, text="3. Kết quả THD và clipping", padding=5)
        results.pack(fill="both", expand=True, pady=3)
        self.thd_result_text = tk.Text(results, height=8, wrap="word", state="disabled", font=("TkFixedFont", 9), padx=6, pady=6)
        self.thd_result_text.pack(fill="both", expand=True)
        self.thd_save_button = ttk.Button(page, text="Lưu báo cáo MIC-008 JSON", command=self.save_thd_report, state="disabled")
        self.thd_save_button.pack(anchor="w", pady=2)
        ttk.Label(page, text="THD đo được bao gồm cả loa, đường truyền âm học và DSP của module. Cần nguồn độ méo thấp và giữ nguyên cấu hình để quy kết cho microphone.", foreground="#9b6515", wraplength=950).pack(anchor="w", pady=3)
        ttk.Label(page, textvariable=self.thd_status_var, wraplength=950).pack(anchor="w", pady=(0, 3))
        log_frame = ttk.LabelFrame(page, text="Log MIC-008", padding=4)
        log_frame.pack(fill="x", pady=(2, 0))
        self.thd_log_text = tk.Text(log_frame, height=2, wrap="word", state="disabled", font=("TkFixedFont", 9))
        self.thd_log_text.pack(fill="x")

    def create_frequency_reference_csv(self):
        report = self.frequency_report_data
        if not report or not report.get("channels"):
            messagebox.showwarning("Chưa có đáp tuyến", "Hãy thu đủ ba lượt MIC-005 trước khi tạo CSV đường chuẩn.")
            return
        if not messagebox.askyesno(
            "Xác nhận mẫu chuẩn",
            "Chỉ tạo đường chuẩn từ mẫu đã được xác nhận là mẫu golden/đạt yêu cầu. CSV sẽ lấy trung bình đáp tuyến CH1 và CH2, chuẩn hóa tại 1 kHz. Bạn xác nhận mẫu hiện tại đã được duyệt làm chuẩn?",
        ):
            return
        channels = report["channels"]
        frequencies = channels[0]["frequency_hz"]
        curves = [np.asarray(channel["measured_response_db_relative_1khz"], dtype=np.float64) for channel in channels]
        if len(curves) != CHANNELS or any(len(curve) != len(frequencies) for curve in curves):
            messagebox.showerror("Không tạo được CSV", "Dữ liệu đáp tuyến hai kênh không đồng nhất.")
            return
        mean_curve = np.mean(np.vstack(curves), axis=0)
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "golden"
        default_name = f"MIC-005_reference_{serial}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        selected = filedialog.asksaveasfilename(
            initialdir=self.output_dir_var.get(),
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"),),
        )
        if not selected:
            return
        reference_path = Path(selected)
        try:
            with reference_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("frequency_hz", "reference_db"))
                writer.writerows((f"{frequency:.3f}", f"{level:.4f}") for frequency, level in zip(frequencies, mean_curve))
            self.frequency_reference_csv = reference_path
            self.frequency_reference_var.set(str(reference_path))
            self._log_frequency(f"Đã tạo đường chuẩn từ đáp tuyến trung bình CH1/CH2: {reference_path}")
            messagebox.showinfo(
                "Đã tạo đường chuẩn",
                f"Đã lưu CSV:\n{reference_path}\n\nĐường chuẩn có {len(frequencies)} điểm, chuẩn hóa tại 1 kHz. Hãy chạy MIC-005 lại trên DUT cần kiểm tra để chấm PASS/FAIL.",
            )
        except Exception as exc:
            messagebox.showerror("Không lưu được đường chuẩn", str(exc))

    def _show_step(self, index: int):
        self.step = index
        self.pages[index].tkraise()
        self.progress_var.set(f"Bước {index + 1} / {len(self.STEP_NAMES)}")
        self.progress_bar.configure(value=index + 1)
        for idx, button in enumerate(self.nav_buttons):
            button.state(["pressed"] if idx == index else ["!pressed"])
        self._update_nav()
        if index == 4:
            self._calculate_and_display()

    def _navigate(self, index: int):
        if self.record_kind:
            return
        if index <= self.step:
            if index < self.step and index <= 1 and (self.signal_path or self.noise_path):
                if not messagebox.askyesno("Đo lại từ bước setup", "Quay lại setup/hiệu chuẩn sẽ bỏ kết quả hiện tại khỏi phiên (các WAV đã lưu sẽ được giữ). Tiếp tục?"):
                    return
                self.signal_path = None
                self.noise_path = None
                self.report = None
                self.signal_status_var.set("Chưa thu tín hiệu")
                self.noise_status_var.set("Chưa thu nhiễu nền")
                self._log("Đã xóa kết quả khỏi phiên để setup/hiệu chuẩn lại; WAV cũ vẫn được giữ.", "warn")
            self._show_step(index)
        elif index == self.step + 1 and self._can_advance():
            self._show_step(index)

    def _can_advance(self) -> bool:
        if self.step == 0:
            return all(var.get() for var in self.setup_check_vars) and bool(self.source_var.get()) and bool(self.sink_var.get())
        if self.step == 1:
            try:
                spl = float(self.spl_var.get())
            except ValueError:
                return False
            return self.calibration_ok_var.get() and 93.0 <= spl <= 95.0 and self.play_process is None
        if self.step == 2:
            return self.signal_path is not None and self.signal_path.is_file()
        if self.step == 3:
            return self.noise_path is not None and self.noise_path.is_file()
        return False

    def _update_nav(self):
        if not hasattr(self, "next_button"):
            return
        self.back_button.configure(state="normal" if self.step > 0 and not self.record_kind else "disabled")
        self.next_button.configure(state="normal" if self.step < 4 and self._can_advance() and not self.record_kind else "disabled")
        if self.step == 4:
            self.next_button.configure(text="Hoàn tất")
            self.next_button.configure(state="disabled")
        else:
            self.next_button.configure(text="Tiếp theo →")
        self._update_sensitivity_controls()
        self._update_frequency_controls()
        self._update_thd_controls()
        self._update_self_noise_controls()

    def _next(self):
        if self._can_advance() and self.step < 4:
            self._show_step(self.step + 1)

    def _back(self):
        if self.step > 0 and not self.record_kind:
            self._navigate(self.step - 1)

    def refresh_devices(self):
        try:
            self.sources, default_source = list_capture_sources()
            self.source_combo["values"] = self.sources
            if hasattr(self, "sens_source_combo"):
                self.sens_source_combo["values"] = self.sources
            if hasattr(self, "freq_source_combo"):
                self.freq_source_combo["values"] = self.sources
            if hasattr(self, "thd_source_combo"):
                self.thd_source_combo["values"] = self.sources
            if hasattr(self, "self_noise_source_combo"):
                self.self_noise_source_combo["values"] = self.sources
            current = self.source_var.get()
            hk = next((s for s in self.sources if any(tag in s.lower() for tag in ("hk mic", "cf-ic", "haokai", "arraymic"))), None)
            self.source_var.set(current if current in self.sources else (hk or (default_source if default_source in self.sources else (self.sources[0] if self.sources else ""))))
            self.sinks, default_sink = list_playback_sinks()
            self.sink_combo["values"] = self.sinks
            if hasattr(self, "sens_sink_combo"):
                self.sens_sink_combo["values"] = self.sinks
            if hasattr(self, "freq_sink_combo"):
                self.freq_sink_combo["values"] = self.sinks
            if hasattr(self, "thd_sink_combo"):
                self.thd_sink_combo["values"] = self.sinks
            self.sink_var.set(self.sink_var.get() if self.sink_var.get() in self.sinks else (default_sink if default_sink in self.sinks else (self.sinks[0] if self.sinks else "")))
            self._log(f"Audio routes: {len(self.sources)} input(s), {len(self.sinks)} output(s). Input={self.source_var.get() or 'không có'}", "ok" if self.source_var.get() else "warn")
        except Exception as exc:
            self._log(f"Không lấy được audio route. Cần pactl/parecord và PipeWire Pulse: {exc}", "error")
            messagebox.showerror("Không tìm thấy audio device", str(exc))
        self._update_nav()

    def _update_sensitivity_controls(self):
        if not hasattr(self, "sens_run_button"):
            return
        self._sync_tab_states()
        try:
            spl = float(self.sens_spl_var.get())
            reference = float(self.sens_reference_var.get())
            valid_values = 93.0 <= spl <= 95.0 and math.isfinite(reference)
        except ValueError:
            valid_values = False
        ready = all(var.get() for var in self.sens_check_vars) and valid_values
        ready = ready and bool(self.source_var.get()) and bool(self.sink_var.get())
        self.sens_run_button.configure(state="normal" if ready and not self.record_kind and not self.sensitivity_active else "disabled")

    def _log_sensitivity(self, message: str):
        if not hasattr(self, "sens_log_text"):
            return
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        self.sens_log_text.configure(state="normal")
        self.sens_log_text.insert("end", f"{stamp}  {message}\n")
        self.sens_log_text.see("end")
        self.sens_log_text.configure(state="disabled")

    def start_sensitivity_series(self):
        if self.record_kind or self.sensitivity_active:
            return
        if not all(var.get() for var in self.sens_check_vars):
            messagebox.showwarning("Chưa đủ điều kiện", "Hoàn tất checklist setup MIC-004 trước khi thu.")
            return
        try:
            spl = float(self.sens_spl_var.get())
            reference = float(self.sens_reference_var.get())
            if not 93.0 <= spl <= 95.0 or not math.isfinite(reference):
                raise ValueError("SPL cần nằm trong 94 ± 1 dB và mức tham chiếu phải là số.")
        except ValueError as exc:
            messagebox.showerror("Thông số chưa hợp lệ", str(exc))
            return
        if not self.source_var.get() or not self.sink_var.get():
            messagebox.showerror("Chưa chọn audio route", "Chọn input HK MIC và output loa.")
            return
        self.stop_playback()
        self.sensitivity_paths = []
        self.sensitivity_report_data = None
        self.sensitivity_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.sensitivity_repeat_index = 1
        self.sensitivity_active = True
        self.sens_progress_var.set(f"0 / {SENSITIVITY_REPEATS} lượt")
        self.sens_status_var.set("Đang chuẩn bị lượt 1…")
        self.sens_result_text.configure(state="normal")
        self.sens_result_text.delete("1.0", "end")
        self.sens_result_text.configure(state="disabled")
        self.save_sensitivity_button.configure(state="disabled")
        self._log_sensitivity("Bắt đầu MIC-004: 1 kHz, 94 dB SPL, 1 m, góc 0°, free-field.")
        self._start_sensitivity_repeat()

    def _start_sensitivity_repeat(self):
        if not self.sensitivity_active:
            return
        self.sens_status_var.set(f"Đang thu lượt {self.sensitivity_repeat_index}/{SENSITIVITY_REPEATS}…")
        self.start_capture("sensitivity")

    def _finish_sensitivity_repeat(self, path: Path):
        self.sensitivity_paths.append(path)
        completed = len(self.sensitivity_paths)
        self.sens_progress_var.set(f"{completed} / {SENSITIVITY_REPEATS} lượt")
        self._log_sensitivity(f"Lượt {completed} đã lưu: {path.name}")
        if completed < SENSITIVITY_REPEATS and self.sensitivity_active:
            self.sensitivity_repeat_index = completed + 1
            self.sens_status_var.set(f"Đã xong lượt {completed}; chuẩn bị lượt {completed + 1}…")
            self.root.after(900, self._start_sensitivity_repeat)
        elif completed == SENSITIVITY_REPEATS:
            self.sensitivity_active = False
            self.sens_status_var.set("Đã thu đủ ba lượt; đang tính sensitivity.")
            self._calculate_sensitivity_and_display()
        else:
            self.sens_status_var.set("Chuỗi đo đã dừng; dữ liệu đã thu không đủ ba lượt.")
        self._update_sensitivity_controls()

    def _calculate_sensitivity_and_display(self):
        try:
            self.sensitivity_report_data = sensitivity_report(
                self.sensitivity_paths,
                float(self.sens_spl_var.get()),
                float(self.sens_reference_var.get()),
            )
            report = self.sensitivity_report_data
            report.update({
                "dut": self.dut_var.get().strip(),
                "serial": self.serial_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "input_source": self.source_var.get(),
                "output_sink": self.sink_var.get(),
                "distance_m": 1.0,
                "angle_degrees": 0,
                "acoustic_field": "free-field",
                "recorded_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                "limitations": [
                    "The two measured channels are processed USB outputs, not raw individual capsule signals.",
                    "DSP, noise suppression and AGC can change the apparent sensitivity; keep settings fixed and record their configuration.",
                ],
            })
            lines = [f"MIC-004 verdict: {report['verdict']}", f"SPL: {report['measured_spl_db_spl']:.2f} dB SPL ({report['pressure_pa']:.4f} Pa)", f"Reference: {report['reference_sensitivity_dbfs_per_pa']:.2f} dBFS/Pa ±{report['acceptance_tolerance_db']:.1f} dB", "", "Kênh   RMS dBFS (3 lượt)          Sensitivity dBFS/Pa (3 lượt)      Trung bình       Đánh giá"]
            for channel in report["channels"]:
                rms_values = " / ".join(f"{value:.2f}" for value in channel["rms_dbfs_repeats"])
                sens_values = " / ".join(f"{value:.2f}" for value in channel["sensitivity_dbfs_per_pa_repeats"])
                verdict = "PASS" if channel["pass"] else "FAIL"
                lines.append(f"CH{channel['channel']}   {rms_values}       {sens_values}       {channel['average_sensitivity_dbfs_per_pa']:.2f}       {verdict}")
                lines.append(f"      Độ lệch so với reference: {channel['difference_from_reference_db']:+.2f} dB; độ lệch chuẩn: {channel['stddev_db']:.2f} dB")
            lines.extend(["", "Công thức: S(dBFS/Pa) = Loutput(dBFS RMS) − 20 log10(p / 1 Pa).", "Các tệp WAV tương ứng:", *[f"- {path}" for path in self.sensitivity_paths]])
            self.sens_result_text.configure(state="normal")
            self.sens_result_text.delete("1.0", "end")
            self.sens_result_text.insert("1.0", "\n".join(lines))
            self.sens_result_text.configure(state="disabled")
            self.sens_status_var.set(f"Hoàn tất MIC-004: {report['verdict']}")
            self.save_sensitivity_button.configure(state="normal")
            self._log_sensitivity(f"Kết quả: {report['verdict']}")
        except Exception as exc:
            self.sensitivity_report_data = None
            self.sens_status_var.set("Không tính được kết quả")
            self.sens_result_text.configure(state="normal")
            self.sens_result_text.delete("1.0", "end")
            self.sens_result_text.insert("1.0", f"Lỗi tính sensitivity: {exc}")
            self.sens_result_text.configure(state="disabled")
            self._log_sensitivity(f"Lỗi tính kết quả: {exc}")

    def save_sensitivity_report(self):
        if not self.sensitivity_report_data:
            return
        out_dir = Path(self.output_dir_var.get()).expanduser()
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
        path = out_dir / f"MIC-004_{serial}_{self.sensitivity_stamp}_result.json"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.sensitivity_report_data, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log_sensitivity(f"Đã lưu báo cáo: {path}")
            messagebox.showinfo("Đã lưu báo cáo", str(path))
        except Exception as exc:
            messagebox.showerror("Không lưu được báo cáo", str(exc))

    def _choose_folder(self):
        folder = filedialog.askdirectory(initialdir=self.output_dir_var.get())
        if folder:
            self.output_dir_var.set(folder)

    def _write_tone(self):
        count = 30 * SAMPLE_RATE
        t = np.arange(count, dtype=np.float64) / SAMPLE_RATE
        pcm = np.round(0.1 * np.sin(2 * np.pi * 1000 * t) * 32767).astype("<i2")
        stereo = np.column_stack((pcm, pcm)).tobytes()
        with wave.open(str(self.tone_path), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(stereo)

    def play_calibration_tone(self):
        if self.play_process is not None:
            return
        if not self.sink_var.get():
            messagebox.showerror("Chưa chọn loa", "Chọn output sink ở bước Chuẩn bị.")
            return
        try:
            if shutil.which("paplay") is None:
                raise RuntimeError("Không tìm thấy paplay.")
            self._write_tone()
            self.play_process = subprocess.Popen(["paplay", "--device", self.sink_var.get(), str(self.tone_path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.tone_button.configure(state="disabled")
            self.stop_tone_button.configure(state="normal")
            self._log("Đang phát tone hiệu chuẩn 1 kHz; đo SPL tại vị trí DUT.")
        except Exception as exc:
            self.play_process = None
            self._log(f"Không phát được tone: {exc}", "error")
            messagebox.showerror("Lỗi phát tone", str(exc))

    def stop_playback(self):
        if self.play_process is not None:
            err = self._stop_process(self.play_process)
            self.play_process = None
            if err:
                self._log(f"paplay: {err}", "warn")
            self._log("Đã dừng tone hiệu chuẩn.")
        if hasattr(self, "tone_button"):
            self.tone_button.configure(state="normal")
            self.stop_tone_button.configure(state="disabled")
        self._update_nav()

    def start_capture(self, kind: str):
        if self.record_kind:
            return
        if kind == "signal" and not self.calibration_ok_var.get():
            messagebox.showwarning("Chưa hiệu chuẩn", "Hoàn tất xác nhận mức 94 dB SPL trước khi thu.")
            return
        if kind == "sensitivity" and not self.sensitivity_active:
            return
        if kind == "frequency" and not self.frequency_active:
            return
        if kind == "thd" and (not self.thd_active or self.thd_active_level not in THD_LEVELS):
            return
        if kind == "self_noise" and not self.self_noise_active:
            return
        if kind == "noise" and self.play_process is not None:
            messagebox.showwarning("Tone đang phát", "Dừng loa trước khi thu noise-only.")
            return
        if not self.source_var.get():
            messagebox.showerror("Chưa có input", "Chọn input source trước khi thu.")
            return
        out_dir = Path(self.output_dir_var.get()).expanduser()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
            if kind == "sensitivity":
                self.record_path = out_dir / f"MIC-004_{serial}_{self.sensitivity_stamp}_rep{self.sensitivity_repeat_index:02d}.wav"
            elif kind == "frequency":
                self.record_path = out_dir / f"MIC-005_{serial}_{self.frequency_stamp}_rep{self.frequency_repeat_index:02d}.wav"
            elif kind == "thd":
                capture_stamp = datetime.now().strftime("%H%M%S_%f")
                self.record_path = out_dir / f"MIC-008_{serial}_{self.thd_stamp}_{self.thd_active_level}dBSPL_{capture_stamp}.wav"
            elif kind == "self_noise":
                self.record_path = out_dir / f"MIC-006_{serial}_{self.self_noise_stamp}_rep{len(self.self_noise_paths) + 1:02d}.wav"
            else:
                self.record_path = out_dir / f"MIC-007_{serial}_{self.test_stamp}_{kind}.wav"
            if kind == "signal":
                self.signal_path = None
                self.noise_path = None
                self.noise_status_var.set("Chưa thu nhiễu nền — cần thu lại sau khi hoàn tất signal.")
            elif kind == "noise":
                self.noise_path = None
            self.capture_process = subprocess.Popen(
                ["parecord", "--device", self.source_var.get(), "--file-format=wav", "--format=s16le", "--rate", str(SAMPLE_RATE), "--channels", str(CHANNELS), str(self.record_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            time.sleep(0.15)
            if self.capture_process.poll() is not None:
                err = self.capture_process.stderr.read().decode("utf-8", errors="replace").strip()
                self.capture_process = None
                raise RuntimeError(err or "parecord đã dừng trước khi bắt đầu.")
            if kind == "self_noise":
                self.self_noise_source_used = self.source_var.get()
                self.self_noise_source_combo.configure(state="disabled")
            if kind in ("signal", "sensitivity", "frequency", "thd"):
                if self.play_process is None:
                    if kind == "frequency":
                        self._write_chirp()
                        playback_path = self.chirp_path
                    else:
                        self._write_tone()
                        playback_path = self.tone_path
                    self.play_process = subprocess.Popen(["paplay", "--device", self.sink_var.get(), str(playback_path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if kind == "signal":
                    self.signal_path = None
                    self.signal_status_var.set("Đang thu tone 1 kHz + nhiễu nền…")
                elif kind == "sensitivity":
                    self.sens_status_var.set(f"Đang thu lượt {self.sensitivity_repeat_index}/{SENSITIVITY_REPEATS}…")
                elif kind == "frequency":
                    self.frequency_status_var.set(f"Đang thu lượt {self.frequency_repeat_index}/{FREQUENCY_REPEATS}…")
                else:
                    self.thd_status_vars[self.thd_active_level].set("Đang thu tone 1 kHz…")
            elif kind == "noise":
                self.noise_path = None
                self.noise_status_var.set("Đang thu nhiễu nền…")
            self.record_kind = kind
            self.record_started = time.monotonic()
            self.self_noise_duration = SELF_NOISE_CAPTURE_SECONDS if kind == "self_noise" else CAPTURE_SECONDS
            self.timer_var.set(f"00:00 / {self.self_noise_duration // 60:02d}:{self.self_noise_duration % 60:02d}")
            if kind == "sensitivity":
                self.sens_run_button.configure(state="disabled")
                self.sens_stop_button.configure(state="normal")
            elif kind == "frequency":
                self.frequency_run_button.configure(state="disabled")
                self.frequency_stop_button.configure(state="normal")
            elif kind == "thd":
                self.thd_capture_buttons[self.thd_active_level].configure(state="disabled")
                self.thd_stop_button.configure(state="normal")
            elif kind == "self_noise":
                self.self_noise_capture_button.configure(state="disabled")
                self.self_noise_stop_button.configure(state="normal")
            else:
                self.capture_buttons[kind].configure(state="disabled")
                self.capture_stop_buttons[kind].configure(state="normal")
            self.status_var.set(f"ĐANG THU {kind.upper()}")
            self._log(f"Bắt đầu thu {kind}: 48 kHz / stereo / PCM16, {self.self_noise_duration} giây.", "ok")
            if kind == "sensitivity":
                self._log_sensitivity(f"Bắt đầu capture lượt {self.sensitivity_repeat_index}: {self.record_path.name}")
            if kind == "frequency":
                self._log_frequency(f"Bắt đầu capture lượt {self.frequency_repeat_index}: {self.record_path.name}")
            if kind == "thd":
                self._log_thd(f"Bắt đầu capture {self.thd_active_level} dB SPL: {self.record_path.name}")
            if kind == "self_noise":
                self._log_self_noise(f"Capture lượt {len(self.self_noise_paths) + 1}: {self.record_path.name}")
            self._update_nav()
        except Exception as exc:
            if self.capture_process is not None:
                self._stop_process(self.capture_process)
                self.capture_process = None
            if self.play_process is not None and kind in ("signal", "sensitivity", "frequency", "thd"):
                self.stop_playback()
            if kind == "sensitivity":
                self.sensitivity_active = False
                self.sens_status_var.set(f"Lỗi bắt đầu lượt thu: {exc}")
                self._update_sensitivity_controls()
            if kind == "frequency":
                self.frequency_active = False
                self.frequency_status_var.set(f"Lỗi bắt đầu lượt thu: {exc}")
                self._update_frequency_controls()
            if kind == "thd":
                failed_level = self.thd_active_level
                self.thd_active = False
                self.thd_active_level = None
                if failed_level is not None:
                    self.thd_status_vars[failed_level].set(f"Lỗi bắt đầu lượt thu: {exc}")
                self._update_thd_controls()
            if kind == "self_noise":
                self.self_noise_source_combo.configure(state="disabled" if self.self_noise_paths else "readonly")
                self.self_noise_active = False
                if not self.self_noise_paths:
                    self._set_self_noise_setup_editable(True)
                index = len(self.self_noise_paths)
                if index < SELF_NOISE_REPEATS:
                    self.self_noise_repeat_status_vars[index].set(f"Lỗi bắt đầu lượt thu: {exc}")
                self.self_noise_status_var.set(f"Lỗi bắt đầu lượt thu: {exc}")
                self._update_self_noise_controls()
            self._log(f"Không bắt đầu được capture: {exc}", "error")
            messagebox.showerror("Lỗi thu âm", str(exc))

    def stop_capture(self):
        if not self.record_kind:
            return
        kind = self.record_kind
        path = self.record_path
        thd_level = self.thd_active_level if kind == "thd" else None
        error = self._stop_process(self.capture_process)
        self.capture_process = None
        if kind in ("signal", "sensitivity", "frequency", "thd"):
            self.stop_playback()
        self.record_kind = None
        self.record_path = None
        if kind == "sensitivity":
            self.sens_stop_button.configure(state="disabled")
        elif kind == "frequency":
            self.frequency_stop_button.configure(state="disabled")
        elif kind == "thd":
            self.thd_stop_button.configure(state="disabled")
        elif kind == "self_noise":
            self.self_noise_stop_button.configure(state="disabled")
        else:
            self.capture_buttons[kind].configure(state="normal")
            self.capture_stop_buttons[kind].configure(state="disabled")
        self.status_var.set("Đang xử lý bản thu")
        try:
            if path is None or not path.exists():
                raise RuntimeError(error or "Không có file WAV được tạo.")
            with wave.open(str(path), "rb") as wav:
                frames = wav.getnframes()
                rate = wav.getframerate()
                channels = wav.getnchannels()
            duration = frames / rate if rate else 0
            required_duration = SELF_NOISE_CAPTURE_SECONDS if kind == "self_noise" else CAPTURE_SECONDS
            if duration < required_duration - 0.5:
                test_name = "MIC-005" if kind == "frequency" else ("MIC-004" if kind == "sensitivity" else ("MIC-008" if kind == "thd" else "MIC-007"))
                if kind == "self_noise":
                    test_name = SELF_NOISE_ID
                raise RuntimeError(f"Bản thu chỉ dài {duration:.1f}s; {test_name} cần đủ {required_duration} giây. Thu lại bước này.")
            if kind == "signal":
                self.signal_path = path
                self.signal_status_var.set(f"Đã thu {duration:.2f}s · {path}\nMức tham chiếu đã đo: {self.spl_var.get()} dB SPL")
            elif kind == "noise":
                self.noise_path = path
                self.noise_status_var.set(f"Đã thu {duration:.2f}s · {path}")
            elif kind == "sensitivity":
                self.sens_status_var.set(f"Đã hoàn tất capture lượt {self.sensitivity_repeat_index}.")
            elif kind == "frequency":
                self.frequency_status_var.set(f"Đã hoàn tất capture lượt {self.frequency_repeat_index}.")
            elif kind == "self_noise":
                self.self_noise_status_var.set(f"Đã hoàn tất lượt {len(self.self_noise_paths) + 1}.")
            else:
                self.thd_status_vars[thd_level].set("Đang phân tích THD…")
            self._log(f"Đã lưu {kind}: {path} ({duration:.2f}s, {channels} kênh).", "ok")
            if error:
                self._log(f"parecord: {error}", "warn")
            self.status_var.set("Bản thu đã lưu")
            if kind == "sensitivity":
                self._finish_sensitivity_repeat(path)
            elif kind == "frequency":
                self._finish_frequency_repeat(path)
            elif kind == "thd":
                self.thd_active_level = None
                self._finish_thd_capture(path, thd_level)
            elif kind == "self_noise":
                self._finish_self_noise_capture(path)
        except Exception as exc:
            self.status_var.set("Lỗi bản thu")
            self._log(f"Bản thu không hợp lệ: {exc}", "error")
            if kind == "sensitivity":
                self.sensitivity_active = False
                self.sens_status_var.set(f"Lượt thu không hợp lệ: {exc}")
                self._log_sensitivity(f"Lượt bị loại: {exc}")
            elif kind == "frequency":
                self.frequency_active = False
                self.frequency_status_var.set(f"Lượt thu không hợp lệ: {exc}")
                self._log_frequency(f"Lượt bị loại: {exc}")
            elif kind == "thd":
                self.thd_active = False
                self.thd_active_level = None
                if thd_level is not None:
                    self.thd_status_vars[thd_level].set(f"Lượt thu không hợp lệ: {exc}")
                self._log_thd(f"Capture MIC-008 bị loại: {exc}")
            elif kind == "self_noise":
                self.self_noise_active = False
                self.self_noise_source_combo.configure(state="disabled" if self.self_noise_paths else "readonly")
                index = len(self.self_noise_paths)
                if index < SELF_NOISE_REPEATS:
                    self.self_noise_repeat_status_vars[index].set(f"Lượt thu không hợp lệ: {exc}")
                self.self_noise_status_var.set(f"Lượt thu không hợp lệ: {exc}")
                self._log_self_noise(f"Capture MIC-006 bị loại: {exc}")
            messagebox.showerror("Bản thu không hợp lệ", str(exc))
        if kind == "sensitivity":
            self._update_sensitivity_controls()
        elif kind == "frequency":
            self._update_frequency_controls()
        elif kind == "thd":
            self._update_thd_controls()
        elif kind == "self_noise":
            self._update_self_noise_controls()
        self._update_nav()

    @staticmethod
    def _stop_process(proc: subprocess.Popen | None) -> str:
        if proc is None:
            return ""
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            _, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
        return stderr.decode("utf-8", errors="replace").strip() if stderr else ""

    def _calculate_and_display(self):
        if self.signal_path is None or self.noise_path is None:
            return
        try:
            self.report = channel_report(self.signal_path, self.noise_path)
            self.report.update({
                "dut": self.dut_var.get().strip(),
                "serial": self.serial_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "input_source": self.source_var.get(),
                "output_sink": self.sink_var.get(),
                "measured_spl_db_spl": float(self.spl_var.get()),
                "frequency_hz": 1000,
                "weighting": "A",
                "recorded_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                "signal_wav": str(self.signal_path),
                "noise_wav": str(self.noise_path),
                "limitations": [
                    "The reported channels are processed USB output channels, not four independent raw capsule channels.",
                    "The result depends on the device DSP/AGC configuration; keep it unchanged for both captures.",
                    "The manufacturer's 64 dBA claim may use a different fixture, bandwidth or measurement procedure; confirm comparability before supplier acceptance.",
                ],
            })
            text = [f"Verdict: {self.report['verdict']}", "", "Channel    Signal+noise (dBAFS)    Noise (dBAFS)    SNR (dBA)    Result"]
            for ch in self.report["channels"]:
                snr = "n/a" if ch["snr_dba"] is None else f"{ch['snr_dba']:.2f}"
                result = "PASS" if ch["pass"] else "FAIL"
                target = " · đạt mục tiêu thiết kế" if ch["design_target_met"] else ""
                text.append(f"CH{ch['channel']}         {ch['signal_plus_noise_dbfs']:.2f}                 {ch['noise_dbfs']:.2f}          {snr}       {result}{target}")
            text.extend(["", "Phương pháp: A-weighted RMS; bỏ 0.5 giây đầu/cuối. Trừ công suất noise-only khỏi tone-on trước khi tính SNR.", f"Tiêu chí pass: mỗi kênh ≥ {SNR_PASS_DB:.0f} dBA. Mục tiêu thiết kế: {SNR_TARGET_LOW_DB:.0f}–{SNR_TARGET_HIGH_DB:.0f} dBA.", f"Signal WAV: {self.signal_path}", f"Noise WAV:  {self.noise_path}"])
            self.result_text.configure(state="normal")
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", "\n".join(text))
            self.result_text.configure(state="disabled")
            self.save_report_button.configure(state="normal")
            self._log(f"Đã tính SNR: {self.report['verdict']}; " + ", ".join(f"CH{c['channel']}={c['snr_dba']:.2f} dBA" if c["snr_dba"] is not None else f"CH{c['channel']} không hợp lệ" for c in self.report["channels"]), "ok" if self.report["verdict"] == "PASS" else "warn")
        except Exception as exc:
            self.report = None
            self.result_text.configure(state="normal")
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", f"Không thể tính SNR: {exc}\n\nKiểm tra hai WAV, thời lượng, sample rate và số kênh. Thu lại nếu cần.")
            self.result_text.configure(state="disabled")
            self._log(f"Lỗi phân tích SNR: {exc}", "error")

    def save_report(self):
        if not self.report:
            return
        output_dir = Path(self.output_dir_var.get()).expanduser()
        serial = re.sub(r"[^A-Za-z0-9_-]+", "_", self.serial_var.get().strip()) or "unit"
        report_path = output_dir / f"MIC-007_{serial}_{self.test_stamp}_result.json"
        try:
            report_path.write_text(json.dumps(self.report, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log(f"Đã lưu báo cáo: {report_path}", "ok")
            messagebox.showinfo("Đã lưu kết quả", f"Báo cáo JSON đã lưu tại:\n{report_path}")
        except Exception as exc:
            messagebox.showerror("Không lưu được", str(exc))
            self._log(f"Không lưu được báo cáo: {exc}", "error")

    def reset_test(self):
        if self.record_kind:
            messagebox.showwarning("Đang thu", "Dừng capture trước khi bắt đầu lại.")
            return
        if not messagebox.askyesno("Làm lại MIC-007", "Bắt đầu lượt MIC-007 mới? Các WAV cũ sẽ được giữ nguyên."):
            return
        self.signal_path = None
        self.noise_path = None
        self.report = None
        self.test_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.signal_status_var.set("Chưa thu tín hiệu")
        self.noise_status_var.set("Chưa thu nhiễu nền")
        self.calibration_ok_var.set(False)
        for var in self.setup_check_vars:
            var.set(False)
        self._show_step(0)
        self._log("Bắt đầu lượt MIC-007 mới; các WAV cũ được giữ nguyên.")

    def _log(self, message: str, level: str = "info"):
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{stamp}  {message}\n", level)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll(self):
        if self.record_kind:
            elapsed = time.monotonic() - self.record_started
            duration = SELF_NOISE_CAPTURE_SECONDS if self.record_kind == "self_noise" else CAPTURE_SECONDS
            self.timer_var.set(f"{int(elapsed)//60:02d}:{int(elapsed)%60:02d} / {duration // 60:02d}:{duration % 60:02d}")
            if elapsed >= duration:
                self.stop_capture()
            elif self.capture_process is None or self.capture_process.poll() is not None:
                self._log("Tiến trình parecord dừng bất thường.", "error")
                self.stop_capture()
        if self.play_process is not None and self.play_process.poll() is not None:
            _, err = self.play_process.communicate()
            detail = err.decode("utf-8", errors="replace").strip() if err else ""
            self.play_process = None
            self.tone_button.configure(state="normal")
            self.stop_tone_button.configure(state="disabled")
            playback_minimum = CHIRP_SECONDS - 0.5 if self.record_kind == "frequency" else CAPTURE_SECONDS - 0.5
            if self.record_kind in ("signal", "sensitivity", "frequency", "thd") and time.monotonic() - self.record_started < playback_minimum:
                self._log("Phát tone/chirp kết thúc quá sớm; lượt thu sẽ bị loại. " + detail, "error")
                self.stop_capture()
            elif detail:
                self._log(f"paplay: {detail}", "warn")
        self.root.after(200, self._poll)

    def _on_close(self):
        self.sensitivity_active = False
        self.frequency_active = False
        self.thd_active = False
        self.self_noise_active = False
        if self.record_kind:
            self.stop_capture()
        self.stop_playback()
        self.root.destroy()


def main():
    root = tk.Tk()
    MicSNRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
