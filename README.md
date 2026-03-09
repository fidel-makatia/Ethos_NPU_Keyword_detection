# Ethos_NPU_Keyword_detection

Real-time keyword spotting on the **NXP i.MX93 FRDM** board using the **Arm Ethos-U65 NPU**. The system records audio from a USB microphone, extracts MFCC features in pure NumPy, and runs inference on a quantized INT8 KWS MicroNet model — achieving **sub-1ms inference** on the NPU.

## Overview

This project demonstrates edge AI keyword spotting using the Arm Ethos-U65 neural processing unit on the NXP i.MX93 FRDM evaluation board. It uses a pretrained **KWS MicroNet Medium** model from the [Arm ML Zoo](https://github.com/ARM-software/ML-zoo) — no training or fine-tuning required.

### Supported Keywords

| | | | | | |
|---|---|---|---|---|---|
| **yes** | **no** | **up** | **down** | **left** | **right** |
| **on** | **off** | **stop** | **go** | silence | unknown |

### Performance

| Metric | Value |
|---|---|
| NPU Inference Time | ~0.9 ms |
| Model Size | 178 KB (INT8 quantized) |
| NPU Operator Coverage | 100% (13/13 ops on NPU, 0 on CPU) |
| Model Accuracy | 95.8% (on Google Speech Commands v2) |
| Audio Input | 1 second @ 16 kHz, mono |
| MFCC Features | 49 frames x 10 coefficients |

## Architecture

```
USB Microphone (16kHz mono)
        |
        v
  arecord (ALSA) ──> WAV file (1 second)
        |
        v
  MFCC Extraction (pure NumPy)
  - 40ms window, 20ms stride
  - 40 Mel filters, 10 MFCC coefficients
  - Periodic Hann window
  - Matches TensorFlow's AudioSpectrogram + Mfcc ops
        |
        v
  INT8 Quantization
  - scale=0.20109497, zero_point=-5
        |
        v
  Ethos-U65 NPU (/dev/ethosu0)
  - Vela-compiled TFLite model
  - ethosu.interpreter API
        |
        v
  Softmax + Keyword Classification
  - 12 output classes
  - Confidence threshold filtering
```

## Hardware Requirements

- **NXP i.MX93 FRDM** evaluation board (or any i.MX93 board with Ethos-U65)
- **USB microphone** (tested with EMEET SmartCam C950, any USB mic works)
- Linux BSP with Ethos-U65 NPU driver and firmware
- WiFi or Ethernet connection (for the web UI)

### Board Software Requirements

- Linux kernel with Ethos-U65 support (tested: 6.6.36-lts-next)
- NPU firmware: `/lib/firmware/ethosu_firmware`
- Python 3.12+
- `ethosu` Python package (v0.1.0) — provides `ethosu.interpreter`
- `tflite-runtime` (v2.16.2) — for optional CPU comparison
- `numpy`
- `flask`
- ALSA utilities (`arecord`)

## Project Structure

```
.
├── README.md
├── app.py              # Flask web UI + NPU inference (main application)
├── kws_demo.py         # CLI-only version (terminal output, NPU + CPU comparison)
└── models/
    ├── kws_micronet_m.tflite   # KWS MicroNet Medium (178 KB, INT8)
    └── kws_micronet_s.tflite   # KWS MicroNet Small (114 KB, INT8)
```

### File Descriptions

- **`app.py`** — Full-featured Flask web application with a real-time web UI. Auto-starts keyword detection on launch. Prints all detections to the terminal. Provides a REST API (`/api/start`, `/api/stop`, `/api/status`) and a responsive dark-themed web dashboard showing the detected keyword, confidence, inference time, and detection history.

- **`kws_demo.py`** — Lightweight CLI-only demo. Runs both NPU and CPU inference side by side for comparison. Prints detected keywords directly to the terminal. No web server or dependencies beyond `numpy`, `ethosu`, and `tflite-runtime`.

- **`models/kws_micronet_m.tflite`** — Pretrained KWS MicroNet Medium model from Arm ML Zoo. INT8 quantized, input shape `[1, 49, 10, 1]`, output shape `[1, 12]`. This is the uncompiled model — must be compiled with Vela before running on the NPU.

- **`models/kws_micronet_s.tflite`** — Smaller variant (114 KB). Same architecture but fewer parameters.

## Setup and Deployment

### Step 1: Clone the Repository

```bash
git clone https://github.com/fidel-makatia/Ethos_NPU_Keyword_detection.git
cd Ethos_NPU_Keyword_detection
```

### Step 2: Copy Files to the Board

```bash
# Copy the entire project to the board
scp -r . root@<board-ip>:/opt/npu_kws/

# Copy the model to /tmp for Vela compilation
scp models/kws_micronet_m.tflite root@<board-ip>:/tmp/
```

### Step 3: Compile the Model with Vela (on the board)

The TFLite model must be compiled with Arm's Vela compiler to run on the Ethos-U65 NPU. **This must be done on the board** (or with the matching Vela version — 3.12.0).

```bash
ssh root@<board-ip>

# CRITICAL: Must use --memory-mode Dedicated_Sram (NOT Shared_Sram)
# Shared_Sram produces models that run but give WRONG numerical output
vela /tmp/kws_micronet_m.tflite \
    --accelerator-config ethos-u65-256 \
    --system-config Ethos_U65_High_End \
    --memory-mode Dedicated_Sram \
    --config /usr/lib/python3.12/site-packages/ethosu/config_files/Arm/vela.ini \
    --output-dir /tmp/
```

Expected output:
```
Network summary for kws_micronet_m
  Total SRAM used          12.88 KiB
  Total Off-chip Flash used  178.55 KiB
  NPU operators             13 (100.0%)
  CPU operators               0 (0.0%)
```

The compiled model will be at `/tmp/kws_micronet_m_vela.tflite`.

> **WARNING**: Using `--memory-mode Shared_Sram` instead of `Dedicated_Sram` will produce a model that loads and runs without errors, but produces **incorrect inference results**. This is a known issue with the i.MX93 BSP. Always use `Dedicated_Sram`.

### Step 4: Identify Your Microphone

```bash
# List audio capture devices
arecord -l
```

Look for your USB microphone. Example output:
```
card 1: C950 [SmartCam C950], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
```

If your mic is on a different card/device, update the `AUDIO_DEVICE` variable in `app.py` and `kws_demo.py`:
```python
AUDIO_DEVICE = "hw:1,0"   # Change to match your mic (card:device)
```

### Step 5: Test Audio Recording

```bash
# Record a 1-second test clip
arecord -D hw:1,0 -f S16_LE -r 16000 -c 1 -d 1 /tmp/test.wav

# Play it back (if speakers are available)
aplay /tmp/test.wav
```

## Running the Demo

### Option A: Flask Web UI (Recommended)

```bash
cd /opt/npu_kws
python3 -u app.py
```

This will:
1. Start the Flask web server on port **5003**
2. Auto-start keyword detection immediately
3. Print all detections to the terminal in real time:
   ```
   KWS Demo — http://0.0.0.0:5003
   Auto-starting keyword detection... speak into the mic!
        unknown  71%  [0.9ms]
        unknown  62%  [0.9ms]
     >>      yes  85%  [0.9ms]
        unknown  58%  [0.9ms]
     >>       no  72%  [0.9ms]
   ```

Open a browser and navigate to `http://<board-ip>:5003` to see the web dashboard with:
- Large keyword display with confidence bar
- Keyword grid highlighting the detected word
- NPU inference time, total inferences, and confidence stats
- Detection history log

To run in the background:
```bash
nohup python3 -u app.py > /tmp/kws_output.log 2>&1 &

# Watch detections in real time
tail -f /tmp/kws_output.log
```

### Option B: CLI Demo (Terminal Only)

```bash
cd /opt/npu_kws
python3 kws_demo.py
```

This runs both **NPU and CPU inference** side by side for comparison:
```
============================================================
  Keyword Spotting Demo — NXP i.MX93 + Ethos-U65 NPU
  Model: KWS MicroNet Medium (178 KB, 95.8% accuracy)
  Keywords: yes no up down left right on off stop go
  Mic: EMEET SmartCam C950 (USB)
============================================================

Listening... (Ctrl+C to stop)

  [Recording 1s...] NPU:      yes (87%) [0.9ms]  CPU:      yes (85%) [12.3ms]  [OK]
  [Recording 1s...] NPU:  unknown (71%) [0.9ms]  CPU:  unknown (69%) [11.8ms]  [OK]
```

The `[OK]` indicator means NPU and CPU agree on the prediction. `[DIFF]` means they disagree (rare, due to INT8 quantization differences).

## Testing Guide

### Quick Functionality Test

1. **SSH into the board** and start the demo:
   ```bash
   ssh root@<board-ip>
   cd /opt/npu_kws
   python3 -u app.py
   ```

2. **Speak keywords clearly** into the microphone, one at a time, with a brief pause between each:
   - Say: **"yes"** — expect `>> yes` with >60% confidence
   - Say: **"no"** — expect `>> no` with >60% confidence
   - Say: **"stop"** — expect `>> stop` with >60% confidence
   - Say: **"go"** — expect `>> go` with >50% confidence
   - Stay silent — expect `unknown` or `silence`

3. **Check the web UI** at `http://<board-ip>:5003`:
   - Click "Start Listening" if auto-start is not active
   - Speak keywords and watch them appear on the dashboard
   - Check the detection history at the bottom

### NPU vs CPU Comparison Test

Use `kws_demo.py` to verify NPU and CPU produce matching results:
```bash
python3 kws_demo.py
```

Speak several keywords and verify:
- Both NPU and CPU detect the same keyword → `[OK]`
- NPU inference time should be ~0.9ms vs CPU ~12ms (>10x faster)

### Automated Test with Pre-recorded Audio

You can test with a pre-recorded WAV file instead of live audio:

```bash
# Record a keyword
arecord -D hw:1,0 -f S16_LE -r 16000 -c 1 -d 1 /tmp/test_yes.wav
# (say "yes" while recording)

# Use Python to test inference directly
python3 -c "
import numpy as np, wave
from kws_demo import compute_mfcc, run_npu, LABELS, SAMPLE_RATE, NUM_MFCC, WINDOW_MS, STRIDE_MS

with wave.open('/tmp/test_yes.wav', 'rb') as wf:
    raw = wf.readframes(wf.getnframes())
audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
mfcc = compute_mfcc(audio, SAMPLE_RATE, num_mfcc=NUM_MFCC, window_ms=WINDOW_MS, stride_ms=STRIDE_MS)
logits, ms = run_npu(mfcc)
probs = np.exp(logits) / np.sum(np.exp(logits))
idx = np.argmax(probs)
print(f'Detected: {LABELS[idx]} ({probs[idx]:.0%}) in {ms:.1f}ms')
"
```

### Web API Test

The Flask app exposes a REST API you can test with `curl`:

```bash
# Start listening
curl -X POST http://<board-ip>:5003/api/start

# Get current status
curl http://<board-ip>:5003/api/status
# Returns: {"confidence":0.71,"history":[...],"keyword":"unknown","npu_ms":0.9,"running":true,"total_inferences":42}

# Stop listening
curl -X POST http://<board-ip>:5003/api/stop
```

### Troubleshooting

| Problem | Solution |
|---|---|
| `audio open error: Device or resource busy` | Kill previous processes: `fuser -k /dev/snd/*` |
| `ERROR: Vela model not found` | Run the Vela compilation step (Step 3) |
| NPU gives wrong results | Re-compile with `--memory-mode Dedicated_Sram` (NOT `Shared_Sram`) |
| Model always says "go" or "unknown" | Normal for ambient noise — speak keywords clearly and close to the mic |
| `ModuleNotFoundError: ethosu` | The `ethosu` package is only available on the board's BSP Python |
| `arecord: command not found` | Install ALSA utilities: `apt install alsa-utils` |
| Web UI not loading | Check firewall; ensure port 5003 is open |

## Model Details

The KWS MicroNet model is from Arm's ML Zoo, designed specifically for microcontroller and NPU deployment:

- **Architecture**: MicroNet (efficient CNN for keyword spotting)
- **Training Dataset**: Google Speech Commands v2
- **Quantization**: Full INT8 (weights and activations)
- **Input**: 49 MFCC frames x 10 coefficients (from 1 second of 16kHz audio)
- **Output**: 12-class probability distribution
- **Source**: [ARM-software/ML-zoo](https://github.com/ARM-software/ML-zoo/tree/master/models/keyword_spotting/micronet_medium/tflite_int8)

### MFCC Feature Extraction

The MFCC computation is implemented in pure NumPy (no scipy or librosa dependency) and matches TensorFlow's `AudioSpectrogram` + `Mfcc` ops:

1. **Framing**: 40ms window, 20ms stride (49 frames for 1 second)
2. **Windowing**: Periodic Hann window
3. **FFT**: Magnitude-squared spectrum (no normalization)
4. **Mel Filterbank**: 40 triangular filters, 20 Hz to 8000 Hz
5. **Log Compression**: `log(mel + 1e-12)`
6. **DCT-II**: Orthogonal normalization, 10 coefficients

## License

The KWS MicroNet models are from the [Arm ML Zoo](https://github.com/ARM-software/ML-zoo) and are provided under the Apache 2.0 License.
