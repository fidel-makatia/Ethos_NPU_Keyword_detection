#!/usr/bin/env python3
"""
KWS Web Demo — Flask app with real-time keyword spotting on Ethos-U65 NPU.
Access at http://<board-ip>:5003
"""

import os
import sys
import time
import wave
import math
import json
import subprocess
import threading
import numpy as np
from flask import Flask, render_template_string, jsonify

# ── Config ────────────────────────────────────────────────────────────────────
VELA_MODEL = "/tmp/kws_micronet_m_vela.tflite"
AUDIO_DEVICE = "hw:1,0"
SAMPLE_RATE = 16000
NUM_MFCC = 10
WINDOW_MS = 40
STRIDE_MS = 20
NUM_FRAMES = 49
INPUT_SCALE = 0.20109497
INPUT_ZERO_POINT = -5
OUTPUT_SCALE = 0.05605359
OUTPUT_ZERO_POINT = -54
LABELS = ["silence", "unknown", "yes", "no", "up", "down",
          "left", "right", "on", "off", "stop", "go"]

app = Flask(__name__)

# ── State ─────────────────────────────────────────────────────────────────────
state = {
    "running": False,
    "keyword": "",
    "confidence": 0.0,
    "npu_ms": 0.0,
    "total_inferences": 0,
    "history": [],
}
state_lock = threading.Lock()
npu_interp = None


# ── MFCC (pure numpy) ────────────────────────────────────────────────────────

def hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def create_mel_filterbank(num_filters, fft_size, sample_rate, low_freq=20, high_freq=None):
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

def compute_mfcc(audio, sample_rate):
    window_size = int(sample_rate * WINDOW_MS / 1000)
    stride_size = int(sample_rate * STRIDE_MS / 1000)
    target_samples = sample_rate
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    else:
        audio = audio[:target_samples]

    num_frames = 1 + (len(audio) - window_size) // stride_size
    frames = np.zeros((num_frames, window_size))
    for i in range(num_frames):
        start = i * stride_size
        frames[i] = audio[start:start + window_size]

    # Periodic Hann window (matching TF)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(window_size) / window_size)
    frames *= window
    mag = np.abs(np.fft.rfft(frames, n=window_size))
    power = mag ** 2  # No /window_size — matches TF AudioSpectrogram

    mel_fb = create_mel_filterbank(40, window_size, sample_rate)
    mel_spec = np.maximum(np.dot(power, mel_fb.T), 1e-12)
    log_mel = np.log(mel_spec)

    n_filters = log_mel.shape[1]
    dct = np.zeros((NUM_MFCC, n_filters))
    for i in range(NUM_MFCC):
        for j in range(n_filters):
            dct[i, j] = math.cos(math.pi * i * (2 * j + 1) / (2 * n_filters))
    # Ortho normalization
    dct[0] *= math.sqrt(1.0 / n_filters)
    dct[1:] *= math.sqrt(2.0 / n_filters)

    mfcc = np.dot(log_mel, dct.T)
    if mfcc.shape[0] < NUM_FRAMES:
        mfcc = np.pad(mfcc, ((0, NUM_FRAMES - mfcc.shape[0]), (0, 0)))
    else:
        mfcc = mfcc[:NUM_FRAMES]
    return mfcc


# ── NPU Inference ─────────────────────────────────────────────────────────────

def run_npu(mfcc):
    global npu_interp
    if npu_interp is None:
        from ethosu.interpreter import Interpreter
        npu_interp = Interpreter(VELA_MODEL)

    inp = np.clip(np.round(mfcc / INPUT_SCALE + INPUT_ZERO_POINT), -128, 127).astype(np.int8)
    inp = inp.reshape(1, NUM_FRAMES, NUM_MFCC, 1)

    npu_interp.set_input(0, inp)
    t0 = time.perf_counter()
    npu_interp.invoke(timeout_nanos=10_000_000_000)
    ms = (time.perf_counter() - t0) * 1000

    out = npu_interp.get_output(0)
    logits = (out.astype(np.float32) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE
    probs = np.exp(logits[0]) / np.sum(np.exp(logits[0]))
    return probs, ms


# ── Audio + Inference Loop ────────────────────────────────────────────────────

def inference_loop():
    global state
    while state["running"]:
        try:
            wav_path = "/tmp/kws_input.wav"
            subprocess.run(
                ["arecord", "-D", AUDIO_DEVICE, "-f", "S16_LE",
                 "-r", str(SAMPLE_RATE), "-c", "1", "-d", "1", "-q", wav_path],
                check=True, capture_output=True, timeout=5
            )

            with wave.open(wav_path, "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

            mfcc = compute_mfcc(audio, SAMPLE_RATE)
            probs, npu_ms = run_npu(mfcc)

            idx = np.argmax(probs)
            label = LABELS[idx]
            conf = float(probs[idx])

            # Print every detection to terminal
            if label not in ("silence", "unknown"):
                print(f"  >> {label:>8s}  {conf:.0%}  [{npu_ms:.1f}ms]", flush=True)
            else:
                print(f"     {label:>8s}  {conf:.0%}  [{npu_ms:.1f}ms]", flush=True)

            with state_lock:
                state["keyword"] = label
                state["confidence"] = round(conf, 3)
                state["npu_ms"] = round(npu_ms, 2)
                state["total_inferences"] += 1
                if label not in ("silence", "unknown") and conf > 0.6:
                    state["history"].append({
                        "keyword": label,
                        "confidence": round(conf, 3),
                        "npu_ms": round(npu_ms, 2),
                        "time": time.strftime("%H:%M:%S"),
                    })
                    state["history"] = state["history"][-20:]

        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            time.sleep(1)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/status")
def api_status():
    with state_lock:
        return jsonify(state)

@app.route("/api/start", methods=["POST"])
def api_start():
    if not state["running"]:
        state["running"] = True
        t = threading.Thread(target=inference_loop, daemon=True)
        t.start()
    return jsonify({"status": "running"})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    state["running"] = False
    return jsonify({"status": "stopped"})


# ── HTML Template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<title>KWS Demo - NXP i.MX93 + Ethos-U65</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #0a0a1a; color: #e0e0e0; min-height: 100vh; }
.header { background: linear-gradient(135deg, #1a1a3e, #2d1b69);
           padding: 20px; text-align: center; border-bottom: 2px solid #4a3f8a; }
.header h1 { font-size: 24px; color: #fff; }
.header p { color: #a0a0c0; font-size: 14px; margin-top: 4px; }
.container { max-width: 800px; margin: 0 auto; padding: 20px; }

.keyword-display { text-align: center; padding: 40px 20px; margin: 20px 0;
                    background: #12122a; border-radius: 16px; border: 1px solid #2a2a5a; }
.keyword-text { font-size: 72px; font-weight: bold; color: #4ade80;
                text-transform: uppercase; min-height: 90px; transition: all 0.2s; }
.keyword-text.silence { color: #555; font-size: 36px; }
.confidence-bar { height: 8px; background: #1a1a3e; border-radius: 4px;
                  margin: 16px auto; max-width: 400px; overflow: hidden; }
.confidence-fill { height: 100%; background: linear-gradient(90deg, #4ade80, #22d3ee);
                   border-radius: 4px; transition: width 0.3s; }

.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 20px 0; }
.stat { background: #12122a; border-radius: 12px; padding: 16px; text-align: center;
        border: 1px solid #2a2a5a; }
.stat-value { font-size: 28px; font-weight: bold; color: #22d3ee; }
.stat-label { font-size: 12px; color: #888; margin-top: 4px; }

.controls { text-align: center; margin: 20px 0; }
.btn { padding: 12px 32px; border: none; border-radius: 8px; font-size: 16px;
       cursor: pointer; font-weight: 600; margin: 0 8px; transition: all 0.2s; }
.btn-start { background: #4ade80; color: #000; }
.btn-start:hover { background: #22c55e; }
.btn-stop { background: #ef4444; color: #fff; }
.btn-stop:hover { background: #dc2626; }
.btn:disabled { opacity: 0.5; cursor: default; }

.keywords-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin: 20px 0; }
.kw-chip { padding: 10px; text-align: center; border-radius: 8px; font-size: 14px;
           font-weight: 600; background: #1a1a3e; border: 1px solid #2a2a5a;
           transition: all 0.3s; text-transform: uppercase; }
.kw-chip.active { background: #4ade80; color: #000; border-color: #4ade80;
                   box-shadow: 0 0 20px rgba(74, 222, 128, 0.3); transform: scale(1.1); }

.history { background: #12122a; border-radius: 12px; padding: 16px; margin: 20px 0;
           border: 1px solid #2a2a5a; max-height: 300px; overflow-y: auto; }
.history h3 { color: #888; font-size: 14px; margin-bottom: 12px; }
.history-item { display: flex; justify-content: space-between; padding: 6px 0;
                border-bottom: 1px solid #1a1a3e; font-size: 14px; }
.history-kw { color: #4ade80; font-weight: 600; text-transform: uppercase; }
.history-meta { color: #666; }
</style>
</head>
<body>

<div class="header">
  <h1>Keyword Spotting Demo</h1>
  <p>NXP i.MX93 FRDM + Arm Ethos-U65 NPU | KWS MicroNet Medium (178 KB)</p>
</div>

<div class="container">
  <div class="controls">
    <button class="btn btn-start" id="startBtn" onclick="start()">Start Listening</button>
    <button class="btn btn-stop" id="stopBtn" onclick="stop()" disabled>Stop</button>
  </div>

  <div class="keyword-display">
    <div class="keyword-text silence" id="kwText">Ready</div>
    <div class="confidence-bar"><div class="confidence-fill" id="confFill" style="width:0%"></div></div>
    <div style="color:#666; font-size:14px; margin-top:8px" id="confText">—</div>
  </div>

  <div class="keywords-grid" id="kwGrid">
    <div class="kw-chip" data-kw="yes">yes</div>
    <div class="kw-chip" data-kw="no">no</div>
    <div class="kw-chip" data-kw="up">up</div>
    <div class="kw-chip" data-kw="down">down</div>
    <div class="kw-chip" data-kw="left">left</div>
    <div class="kw-chip" data-kw="right">right</div>
    <div class="kw-chip" data-kw="on">on</div>
    <div class="kw-chip" data-kw="off">off</div>
    <div class="kw-chip" data-kw="stop">stop</div>
    <div class="kw-chip" data-kw="go">go</div>
  </div>

  <div class="stats">
    <div class="stat">
      <div class="stat-value" id="npuMs">—</div>
      <div class="stat-label">NPU Inference (ms)</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="totalInf">0</div>
      <div class="stat-label">Total Inferences</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="confPct">—</div>
      <div class="stat-label">Confidence</div>
    </div>
  </div>

  <div class="history">
    <h3>Detection History</h3>
    <div id="historyList">No detections yet</div>
  </div>
</div>

<script>
let polling = null;

function start() {
  fetch('/api/start', {method:'POST'}).then(() => {
    document.getElementById('startBtn').disabled = true;
    document.getElementById('stopBtn').disabled = false;
    polling = setInterval(poll, 500);
  });
}

function stop() {
  fetch('/api/stop', {method:'POST'}).then(() => {
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    if (polling) clearInterval(polling);
  });
}

function poll() {
  fetch('/api/status').then(r => r.json()).then(d => {
    const kwText = document.getElementById('kwText');
    const kw = d.keyword || 'silence';
    const conf = d.confidence || 0;

    if (kw === 'silence' || kw === 'unknown') {
      kwText.textContent = kw;
      kwText.className = 'keyword-text silence';
    } else {
      kwText.textContent = kw;
      kwText.className = 'keyword-text';
    }

    document.getElementById('confFill').style.width = (conf * 100) + '%';
    document.getElementById('confText').textContent = kw + ' (' + (conf * 100).toFixed(0) + '%)';
    document.getElementById('npuMs').textContent = d.npu_ms.toFixed(1);
    document.getElementById('totalInf').textContent = d.total_inferences;
    document.getElementById('confPct').textContent = (conf * 100).toFixed(0) + '%';

    // Highlight active keyword chip
    document.querySelectorAll('.kw-chip').forEach(el => {
      el.classList.toggle('active', el.dataset.kw === kw && conf > 0.3);
    });

    // History
    if (d.history && d.history.length > 0) {
      const html = d.history.slice().reverse().map(h =>
        '<div class="history-item"><span class="history-kw">' + h.keyword +
        '</span><span class="history-meta">' + (h.confidence * 100).toFixed(0) +
        '% | ' + h.npu_ms + 'ms | ' + h.time + '</span></div>'
      ).join('');
      document.getElementById('historyList').innerHTML = html;
    }
  });
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("KWS Demo — http://0.0.0.0:5003")
    print("Auto-starting keyword detection... speak into the mic!")
    state["running"] = True
    t = threading.Thread(target=inference_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5003, debug=False)
