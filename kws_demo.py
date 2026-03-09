#!/usr/bin/env python3
"""
Keyword Spotting Demo — NXP i.MX93 + Ethos-U65 NPU
Records audio from USB microphone, extracts MFCC features,
runs KWS MicroNet on NPU via ethosu.interpreter.

Keywords: silence, unknown, yes, no, up, down, left, right, on, off, stop, go

Usage: python3 kws_demo.py
"""

import os
import sys
import time
import wave
import struct
import subprocess
import math
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
VELA_MODEL = "/tmp/kws_micronet_m_vela.tflite"
CPU_MODEL = "/tmp/kws_micronet_m.tflite"
AUDIO_DEVICE = "hw:1,0"       # EMEET SmartCam C950 mic
SAMPLE_RATE = 16000
AUDIO_DURATION = 1.0           # 1 second per inference
NUM_MFCC = 10                  # MFCC coefficients
WINDOW_MS = 40                 # 40ms window
STRIDE_MS = 20                 # 20ms stride
NUM_FRAMES = 49                # Expected frames for 1s audio

# Quantization params (from model inspection)
INPUT_SCALE = 0.20109497
INPUT_ZERO_POINT = -5
OUTPUT_SCALE = 0.05605359
OUTPUT_ZERO_POINT = -54

LABELS = ["silence", "unknown", "yes", "no", "up", "down",
          "left", "right", "on", "off", "stop", "go"]

CONFIDENCE_THRESHOLD = 0.5     # Min confidence to report a keyword


# ── MFCC Computation (pure numpy, no scipy/librosa needed) ────────────────────

def hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def create_mel_filterbank(num_filters, fft_size, sample_rate, low_freq=20, high_freq=None):
    """Create a Mel-scale filterbank matrix."""
    if high_freq is None:
        high_freq = sample_rate / 2

    low_mel = hz_to_mel(low_freq)
    high_mel = hz_to_mel(high_freq)
    mel_points = np.linspace(low_mel, high_mel, num_filters + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bin_points = np.floor((fft_size + 1) * hz_points / sample_rate).astype(int)

    filters = np.zeros((num_filters, fft_size // 2 + 1))
    for i in range(num_filters):
        for j in range(bin_points[i], bin_points[i + 1]):
            filters[i, j] = (j - bin_points[i]) / max(1, bin_points[i + 1] - bin_points[i])
        for j in range(bin_points[i + 1], bin_points[i + 2]):
            filters[i, j] = (bin_points[i + 2] - j) / max(1, bin_points[i + 2] - bin_points[i + 1])

    return filters


def compute_mfcc(audio, sample_rate, num_mfcc=10, window_ms=40, stride_ms=20, num_mel_filters=40):
    """
    Compute MFCC features matching TensorFlow's AudioSpectrogram + Mfcc ops.
    TF AudioSpectrogram uses: Hann window, magnitude_squared=True, no normalization.
    TF Mfcc uses: log(mel + 1e-6), DCT-II with ortho normalization.
    """
    window_size = int(sample_rate * window_ms / 1000)
    stride_size = int(sample_rate * stride_ms / 1000)

    # Pad audio to exactly 1 second if needed
    target_samples = sample_rate
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    elif len(audio) > target_samples:
        audio = audio[:target_samples]

    # Frame the signal
    num_frames = 1 + (len(audio) - window_size) // stride_size
    frames = np.zeros((num_frames, window_size))
    for i in range(num_frames):
        start = i * stride_size
        frames[i] = audio[start:start + window_size]

    # Apply periodic Hann window (matching TF's window_fn)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(window_size) / window_size)
    frames *= window

    # FFT — TF AudioSpectrogram uses magnitude_squared=True, NO division by fft_size
    fft_size = window_size
    mag_spectrum = np.abs(np.fft.rfft(frames, n=fft_size))
    power_spectrum = mag_spectrum ** 2  # No /fft_size — matches TF

    # Mel filterbank (using TF-compatible Hz-to-mel: 1127 * ln(1 + f/700))
    mel_fb = create_mel_filterbank(num_mel_filters, fft_size, sample_rate,
                                    low_freq=20, high_freq=sample_rate // 2)
    mel_spec = np.dot(power_spectrum, mel_fb.T)

    # Log — TF Mfcc uses log(mel_spec) with floor to avoid log(0)
    log_mel = np.log(np.maximum(mel_spec, 1e-12))

    # DCT-II with orthogonal normalization (matching TF's Mfcc op)
    num_filters = log_mel.shape[1]
    dct_matrix = np.zeros((num_mfcc, num_filters))
    for k in range(num_mfcc):
        for n in range(num_filters):
            dct_matrix[k, n] = math.cos(math.pi * k * (2 * n + 1) / (2 * num_filters))
    # Ortho normalization: first row * sqrt(1/N), rest * sqrt(2/N)
    dct_matrix[0] *= math.sqrt(1.0 / num_filters)
    dct_matrix[1:] *= math.sqrt(2.0 / num_filters)

    mfcc = np.dot(log_mel, dct_matrix.T)

    # Ensure exactly NUM_FRAMES frames
    if mfcc.shape[0] < NUM_FRAMES:
        mfcc = np.pad(mfcc, ((0, NUM_FRAMES - mfcc.shape[0]), (0, 0)))
    elif mfcc.shape[0] > NUM_FRAMES:
        mfcc = mfcc[:NUM_FRAMES]

    return mfcc


def read_wav(path):
    """Read a WAV file and return float32 audio samples."""
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_channels > 1:
        samples = samples[::n_channels]  # Take first channel

    return samples, framerate


def record_audio(duration=1.0):
    """Record audio from USB mic using arecord."""
    wav_path = "/tmp/kws_input.wav"
    cmd = [
        "arecord", "-D", AUDIO_DEVICE,
        "-f", "S16_LE", "-r", str(SAMPLE_RATE),
        "-c", "1", "-d", str(int(duration)),
        "-q", wav_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return wav_path


# ── Inference ─────────────────────────────────────────────────────────────────

def run_npu(mfcc_features):
    """Run KWS inference on NPU."""
    from ethosu.interpreter import Interpreter as NPUInterp

    # Quantize MFCC features to INT8
    input_int8 = np.clip(
        np.round(mfcc_features / INPUT_SCALE + INPUT_ZERO_POINT),
        -128, 127
    ).astype(np.int8)

    # Reshape to [1, 49, 10, 1]
    input_int8 = input_int8.reshape(1, NUM_FRAMES, NUM_MFCC, 1)

    npu = NPUInterp(VELA_MODEL)
    npu.set_input(0, input_int8)

    t0 = time.perf_counter()
    npu.invoke(timeout_nanos=10_000_000_000)
    inference_ms = (time.perf_counter() - t0) * 1000

    output_int8 = npu.get_output(0)

    # Dequantize output
    logits = (output_int8.astype(np.float32) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE

    return logits[0], inference_ms


def run_cpu(mfcc_features):
    """Run KWS inference on CPU (for comparison)."""
    from tflite_runtime.interpreter import Interpreter as TFInterp

    input_int8 = np.clip(
        np.round(mfcc_features / INPUT_SCALE + INPUT_ZERO_POINT),
        -128, 127
    ).astype(np.int8)
    input_int8 = input_int8.reshape(1, NUM_FRAMES, NUM_MFCC, 1)

    cpu = TFInterp(CPU_MODEL)
    cpu.allocate_tensors()
    inp_d = cpu.get_input_details()[0]
    out_d = cpu.get_output_details()[0]

    cpu.set_tensor(inp_d["index"], input_int8)

    t0 = time.perf_counter()
    cpu.invoke()
    inference_ms = (time.perf_counter() - t0) * 1000

    output_int8 = cpu.get_tensor(out_d["index"])
    logits = (output_int8.astype(np.float32) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE

    return logits[0], inference_ms


# ── Main Loop ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Keyword Spotting Demo — NXP i.MX93 + Ethos-U65 NPU")
    print("  Model: KWS MicroNet Medium (178 KB, 95.8% accuracy)")
    print("  Keywords: yes no up down left right on off stop go")
    print("  Mic: EMEET SmartCam C950 (USB)")
    print("=" * 60)
    print()

    # Verify model exists
    if not os.path.exists(VELA_MODEL):
        print(f"ERROR: Vela model not found: {VELA_MODEL}")
        sys.exit(1)

    print("Listening... (Ctrl+C to stop)")
    print()

    try:
        while True:
            # Record 1 second of audio
            sys.stdout.write("  [Recording 1s...] ")
            sys.stdout.flush()

            try:
                wav_path = record_audio(1.0)
            except subprocess.CalledProcessError as e:
                print(f"Recording error: {e}")
                time.sleep(1)
                continue

            # Read and compute MFCC
            audio, sr = read_wav(wav_path)
            mfcc = compute_mfcc(audio, sr, num_mfcc=NUM_MFCC,
                                window_ms=WINDOW_MS, stride_ms=STRIDE_MS)

            # Run on NPU
            logits, npu_ms = run_npu(mfcc)

            # Also run on CPU for comparison
            cpu_logits, cpu_ms = run_cpu(mfcc)

            # Get predictions
            npu_probs = np.exp(logits) / np.sum(np.exp(logits))  # softmax
            cpu_probs = np.exp(cpu_logits) / np.sum(np.exp(cpu_logits))

            npu_idx = np.argmax(npu_probs)
            cpu_idx = np.argmax(cpu_probs)
            npu_conf = npu_probs[npu_idx]
            cpu_conf = cpu_probs[cpu_idx]
            npu_label = LABELS[npu_idx]
            cpu_label = LABELS[cpu_idx]

            # Display
            if npu_label in ("silence", "unknown") and npu_conf < 0.8:
                sys.stdout.write(f"... (NPU: {npu_ms:.1f}ms)\r")
            else:
                match = "OK" if npu_label == cpu_label else "DIFF"
                print(f"NPU: {npu_label:>8s} ({npu_conf:.0%}) [{npu_ms:.1f}ms]  "
                      f"CPU: {cpu_label:>8s} ({cpu_conf:.0%}) [{cpu_ms:.1f}ms]  [{match}]")

    except KeyboardInterrupt:
        print("\n\nStopped.")


if __name__ == "__main__":
    main()
