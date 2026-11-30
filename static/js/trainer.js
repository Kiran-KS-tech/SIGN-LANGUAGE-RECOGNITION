/**
 * Sign Language Recognition System - Dataset Collection & Trainer Controller
 * Captures live landmark streams for training custom signs and triggers scikit-learn model retraining.
 */

class TrainerController {
  constructor() {
    this.handTracker = null;
    this.isRecording = false;
    this.recordedSamples = [];
    this.targetSampleCount = 40;
    this.currentLandmarks = null;

    this.dom = {
      labelSelect: document.getElementById("trainer-label-select"),
      customLabelInput: document.getElementById("custom-label-input"),
      startCamBtn: document.getElementById("trainer-start-cam-btn"),
      recordBtn: document.getElementById("record-samples-btn"),
      trainBtn: document.getElementById("trigger-train-btn"),
      algoSelect: document.getElementById("algo-select"),
      progressBar: document.getElementById("record-progress-bar"),
      recordStatus: document.getElementById("record-status-msg"),
      metricsCard: document.getElementById("train-results-card"),
      accVal: document.getElementById("result-accuracy"),
      f1Val: document.getElementById("result-f1"),
      samplesVal: document.getElementById("result-samples"),
      trainStatus: document.getElementById("train-status-msg")
    };

    this.bindEvents();
    this.loadGestureCatalog();
  }

  async loadGestureCatalog() {
    try {
      const res = await fetch("/api/gestures");
      const gestures = await res.json();
      if (this.dom.labelSelect) {
        this.dom.labelSelect.innerHTML = `<option value="">-- Choose Existing Sign --</option>`;
        gestures.forEach(g => {
          const opt = document.createElement("option");
          opt.value = g.label;
          opt.textContent = `${g.label} (${g.category})`;
          this.dom.labelSelect.appendChild(opt);
        });
      }
    } catch (e) {
      console.error("Failed to load gesture catalog:", e);
    }
  }

  bindEvents() {
    if (this.dom.startCamBtn) {
      this.dom.startCamBtn.addEventListener("click", () => this.startCamera());
    }
    if (this.dom.recordBtn) {
      this.dom.recordBtn.addEventListener("click", () => this.startRecordingSession());
    }
    if (this.dom.trainBtn) {
      this.dom.trainBtn.addEventListener("click", () => this.triggerTraining());
    }
  }

  async startCamera() {
    this.handTracker = new HandTracker("trainer-video", "trainer-canvas", (landmarks) => {
      this.currentLandmarks = landmarks;
      if (this.isRecording && landmarks) {
        this.captureSample(landmarks);
      }
    });

    try {
      await this.handTracker.startCamera();
      this.dom.startCamBtn.disabled = true;
      this.dom.startCamBtn.textContent = "Camera Ready";
      this.dom.recordBtn.disabled = false;
    } catch (e) {
      alert("Camera error: " + e.message);
    }
  }

  startRecordingSession() {
    const selected = this.dom.labelSelect ? this.dom.labelSelect.value : "";
    const custom = this.dom.customLabelInput ? this.dom.customLabelInput.value.trim().toUpperCase() : "";
    const targetLabel = custom || selected;

    if (!targetLabel) {
      alert("Please select or enter a gesture label first.");
      return;
    }

    this.recordedSamples = [];
    this.dom.recordBtn.disabled = true;
    this.dom.progressBar.style.width = "0%";

    // 3-second countdown
    let count = 3;
    this.dom.recordStatus.textContent = `Get hand in position... Starting in ${count}s`;
    const countdown = setInterval(() => {
      count--;
      if (count > 0) {
        this.dom.recordStatus.textContent = `Get hand in position... Starting in ${count}s`;
      } else {
        clearInterval(countdown);
        this.dom.recordStatus.textContent = `Recording ${targetLabel}! Hold gesture steady...`;
        this.isRecording = true;
      }
    }, 1000);
  }

  normalizeRawLandmarks(lms) {
    // 63 normalized coordinates relative to wrist
    const coords = [];
    lms.forEach(p => coords.push(p.x, p.y, p.z));
    const wx = coords[0], wy = coords[1], wz = coords[2];

    const rel = [];
    let maxD = 0;
    for (let i = 0; i < 63; i += 3) {
      const rx = coords[i] - wx;
      const ry = coords[i+1] - wy;
      const rz = coords[i+2] - wz;
      rel.push(rx, ry, rz);
      const d = Math.sqrt(rx*rx + ry*ry + rz*rz);
      if (d > maxD) maxD = d;
    }

    if (maxD < 0.0001) maxD = 1.0;
    return rel.map(v => v / maxD);
  }

  captureSample(landmarks) {
    if (this.recordedSamples.length >= this.targetSampleCount) {
      this.finishRecording();
      return;
    }

    const norm = this.normalizeRawLandmarks(landmarks);
    this.recordedSamples.push(norm);

    const pct = Math.round((this.recordedSamples.length / this.targetSampleCount) * 100);
    this.dom.progressBar.style.width = `${pct}%`;
    this.dom.recordStatus.textContent = `Collected ${this.recordedSamples.length} / ${this.targetSampleCount} samples (${pct}%)`;

    if (this.recordedSamples.length >= this.targetSampleCount) {
      this.finishRecording();
    }
  }

  async finishRecording() {
    this.isRecording = false;
    this.dom.recordStatus.textContent = "Uploading samples to dataset...";

    const selected = this.dom.labelSelect ? this.dom.labelSelect.value : "";
    const custom = this.dom.customLabelInput ? this.dom.customLabelInput.value.trim().toUpperCase() : "";
    const label = custom || selected;

    try {
      const res = await fetch("/api/collect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          label: label,
          samples: this.recordedSamples
        })
      });

      const data = await res.json();
      if (res.ok) {
        this.dom.recordStatus.innerHTML = `<span style="color:var(--success)">Saved ${data.count_added} samples for gesture <strong>${label}</strong>!</span>`;
      } else {
        this.dom.recordStatus.textContent = "Error saving samples: " + (data.error || "Unknown");
      }
    } catch (e) {
      this.dom.recordStatus.textContent = "Network error saving samples: " + e.message;
    } finally {
      this.dom.recordBtn.disabled = false;
      this.loadGestureCatalog();
    }
  }

  async triggerTraining() {
    const algo = this.dom.algoSelect ? this.dom.algoSelect.value : "Random Forest";
    this.dom.trainBtn.disabled = true;
    this.dom.trainStatus.innerHTML = `<span class="badge-dot pulsing"></span> Training ${algo} model on dataset... Please wait.`;

    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ algorithm: algo })
      });

      const data = await res.json();
      if (res.ok && data.metrics) {
        const m = data.metrics;
        this.dom.metricsCard.style.display = "block";
        this.dom.accVal.textContent = `${(m.accuracy * 100).toFixed(1)}%`;
        this.dom.f1Val.textContent = m.f1_score.toFixed(3);
        this.dom.samplesVal.textContent = `${m.total_samples} (${m.labels.length} classes)`;
        this.dom.trainStatus.innerHTML = `<span style="color:var(--success); font-weight:bold;">Training Complete! Model deployed.</span>`;
      } else {
        this.dom.trainStatus.textContent = "Training failed: " + (data.detail || "Unknown error");
      }
    } catch (e) {
      this.dom.trainStatus.textContent = "Training error: " + e.message;
    } finally {
      this.dom.trainBtn.disabled = false;
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new TrainerController();
});
