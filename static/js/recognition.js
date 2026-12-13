/**
 * Sign Language Recognition System - Real-time Recognition & Speech Engine
 * Coordinates API inference calls, temporal smoothing (majority voting),
 * sentence accumulator, and browser SpeechSynthesis TTS.
 */

class GestureRecognitionController {
  constructor() {
    this.handTracker = null;
    this.isPredicting = false;
    this.lastPredictTime = 0;
    this.predictIntervalMs = 120; // ~8 predictions/sec for smooth response

    // Temporal Smoothing Buffer
    this.smoothingWindowSize = 5;
    this.predictionHistory = [];
    this.lastStableSign = "";
    this.stableSignHoldCount = 0;
    this.minHoldFrames = 4; // Sign must hold for ~500ms before auto-adding

    // Sentence Accumulator
    this.currentSentence = "";
    this.autoSpeakEnabled = true;

    // TTS Setup
    this.synth = window.speechSynthesis;
    this.voices = [];
    this.selectedVoice = null;
    this.speechRate = 1.0;

    // DOM Elements
    this.dom = {
      predictedText: document.getElementById("predicted-sign"),
      confidenceVal: document.getElementById("confidence-val"),
      confidenceBar: document.getElementById("confidence-bar"),
      handStatus: document.getElementById("hand-status"),
      sentenceBox: document.getElementById("sentence-output"),
      startBtn: document.getElementById("start-cam-btn"),
      stopBtn: document.getElementById("stop-cam-btn"),
      speakBtn: document.getElementById("speak-sentence-btn"),
      clearBtn: document.getElementById("clear-sentence-btn"),
      backspaceBtn: document.getElementById("backspace-btn"),
      spaceBtn: document.getElementById("space-btn"),
      copyBtn: document.getElementById("copy-btn"),
      autoSpeakToggle: document.getElementById("auto-speak-toggle"),
      voiceSelect: document.getElementById("voice-select"),
      dualHandsDetail: document.getElementById("dual-hands-detail")
    };

    this.initTTS();
    this.bindEvents();
  }

  initTTS() {
    if (!this.synth) return;
    const populateVoices = () => {
      this.voices = this.synth.getVoices();
      if (this.dom.voiceSelect) {
        this.dom.voiceSelect.innerHTML = "";
        this.voices.forEach((voice, i) => {
          const opt = document.createElement("option");
          opt.value = i;
          opt.textContent = `${voice.name} (${voice.lang})`;
          if (voice.default || voice.lang.includes("en")) {
            opt.selected = true;
            this.selectedVoice = voice;
          }
          this.dom.voiceSelect.appendChild(opt);
        });
      }
    };

    populateVoices();
    if (this.synth.onvoiceschanged !== undefined) {
      this.synth.onvoiceschanged = populateVoices;
    }
  }

  speak(text) {
    if (!this.synth || !text.trim()) return;
    if (this.synth.speaking) {
      this.synth.cancel();
    }
    const utterance = new SpeechSynthesisUtterance(text);
    if (this.selectedVoice) utterance.voice = this.selectedVoice;
    utterance.rate = this.speechRate;
    utterance.pitch = 1.0;
    this.synth.speak(utterance);
  }

  bindEvents() {
    if (this.dom.startBtn) {
      this.dom.startBtn.addEventListener("click", () => this.start());
    }
    if (this.dom.stopBtn) {
      this.dom.stopBtn.addEventListener("click", () => this.stop());
    }
    if (this.dom.speakBtn) {
      this.dom.speakBtn.addEventListener("click", () => this.speak(this.currentSentence));
    }
    if (this.dom.clearBtn) {
      this.dom.clearBtn.addEventListener("click", () => {
        this.currentSentence = "";
        this.updateSentenceDisplay();
      });
    }
    if (this.dom.backspaceBtn) {
      this.dom.backspaceBtn.addEventListener("click", () => {
        this.currentSentence = this.currentSentence.trimEnd().slice(0, -1);
        this.updateSentenceDisplay();
      });
    }
    if (this.dom.spaceBtn) {
      this.dom.spaceBtn.addEventListener("click", () => {
        this.currentSentence += " ";
        this.updateSentenceDisplay();
      });
    }
    if (this.dom.copyBtn) {
      this.dom.copyBtn.addEventListener("click", () => {
        navigator.clipboard.writeText(this.currentSentence);
        this.dom.copyBtn.textContent = "Copied!";
        setTimeout(() => this.dom.copyBtn.textContent = "Copy", 1500);
      });
    }
    if (this.dom.autoSpeakToggle) {
      this.dom.autoSpeakToggle.addEventListener("change", (e) => {
        this.autoSpeakEnabled = e.target.checked;
      });
    }
    if (this.dom.voiceSelect) {
      this.dom.voiceSelect.addEventListener("change", (e) => {
        this.selectedVoice = this.voices[e.target.value] || null;
      });
    }
  }

  async start() {
    this.handTracker = new HandTracker("webcam-video", "landmark-canvas", (detected) => {
      this.handleLandmarks(detected);
    });

    try {
      await this.handTracker.startCamera();
      if (this.dom.startBtn) this.dom.startBtn.style.display = "none";
      if (this.dom.stopBtn) this.dom.stopBtn.style.display = "inline-flex";
      this.dom.handStatus.innerHTML = `<span class="badge-dot pulsing"></span> Camera Active (Dual-Hand Mode)`;
    } catch (e) {
      alert("Unable to access camera: " + e.message);
    }
  }

  stop() {
    if (this.handTracker) {
      this.handTracker.stopCamera();
    }
    if (this.dom.startBtn) this.dom.startBtn.style.display = "inline-flex";
    if (this.dom.stopBtn) this.dom.stopBtn.style.display = "none";
    this.dom.handStatus.innerHTML = `<span class="badge-dot" style="background:#ef4444"></span> Offline`;
    this.dom.predictedText.textContent = "—";
    this.dom.confidenceVal.textContent = "0%";
    this.dom.confidenceBar.style.width = "0%";
  }

  async handleLandmarks(detected) {
    if (!detected || (Array.isArray(detected) && detected.length === 0)) {
      this.dom.handStatus.innerHTML = `<span class="badge-dot" style="background:#f59e0b"></span> Waiting for hand(s)...`;
      this.predictionHistory = [];
      return;
    }

    // Support both array of hands and single object
    const handsList = Array.isArray(detected) ? detected : [detected];
    const isDual = handsList.length >= 2;

    if (isDual) {
      this.dom.handStatus.innerHTML = `<span class="badge-dot pulsing" style="background:#a855f7"></span> Both Hands Detected`;
    } else {
      const hName = handsList[0].handedness || "Right";
      const dotColor = hName === "Right" ? "#38bdf8" : "#c084fc";
      this.dom.handStatus.innerHTML = `<span class="badge-dot pulsing" style="background:${dotColor}"></span> ${hName} Hand Detected`;
    }

    const now = performance.now();
    if (now - this.lastPredictTime < this.predictIntervalMs || this.isPredicting) {
      return;
    }

    this.lastPredictTime = now;
    this.isPredicting = true;

    try {
      const payload = {
        hands: handsList,
        landmarks: handsList[0].landmarks,
        handedness: isDual ? "Both Hands" : handsList[0].handedness,
        user_id: window.SignAssistAuth ? window.SignAssistAuth.getUserId() : 2,
        text_spoken: this.autoSpeakEnabled
      };

      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (response.ok) {
        const data = await response.json();
        this.processPrediction(data);
      }
    } catch (err) {
      console.error("Inference fetch error:", err);
    } finally {
      this.isPredicting = false;
    }
  }

  processPrediction(data) {
    const rawLabel = data.predicted_label;
    const confidence = data.confidence;
    const isKnown = data.is_known;

    // Temporal Smoothing: Sliding Window Majority Voting
    this.predictionHistory.push({ label: rawLabel, confidence: confidence, isKnown: isKnown });
    if (this.predictionHistory.length > this.smoothingWindowSize) {
      this.predictionHistory.shift();
    }

    // Count votes in window
    const voteCounts = {};
    let confSum = 0;
    this.predictionHistory.forEach(item => {
      voteCounts[item.label] = (voteCounts[item.label] || 0) + 1;
      confSum += item.confidence;
    });

    let majorityLabel = rawLabel;
    let maxVotes = 0;
    for (const [lbl, count] of Object.entries(voteCounts)) {
      if (count > maxVotes) {
        maxVotes = count;
        majorityLabel = lbl;
      }
    }

    const smoothedConf = (confSum / this.predictionHistory.length);

    // Display active detection instantly if high confidence, otherwise use smoothed majority
    let activeLabel = rawLabel;
    if (confidence < 0.60 && this.predictionHistory.length >= 3) {
      activeLabel = majorityLabel;
    }

    // Update UI elements
    this.dom.predictedText.textContent = activeLabel;
    const confPct = Math.round((confidence || smoothedConf) * 100);
    this.dom.confidenceVal.textContent = `${confPct}%`;
    this.dom.confidenceBar.style.width = `${confPct}%`;

    if (this.dom.dualHandsDetail) {
      if (data.is_bimanual) {
        this.dom.dualHandsDetail.innerHTML = `<span style="color:var(--primary); font-weight:700;">🤝 Two-Handed Sign: ${data.description || ''}</span>`;
      } else if (data.hands_detail && data.hands_detail.length >= 2) {
        const h0 = data.hands_detail[0];
        const h1 = data.hands_detail[1];
        this.dom.dualHandsDetail.innerHTML = `<span><strong>${h0.handedness}:</strong> ${h0.label} (${Math.round(h0.confidence*100)}%) &nbsp;&bull;&nbsp; <strong>${h1.handedness}:</strong> ${h1.label} (${Math.round(h1.confidence*100)}%)</span>`;
      } else {
        this.dom.dualHandsDetail.textContent = "";
      }
    }

    if (activeLabel === "Unknown gesture") {
      this.dom.predictedText.style.color = "#94a3b8";
      this.stableSignHoldCount = 0;
      return;
    }

    this.dom.predictedText.style.color = "var(--primary)";

    // Stabilized sign hold detection for sentence builder & auto-speech
    if (activeLabel === this.lastStableSign) {
      this.stableSignHoldCount++;
      if (this.stableSignHoldCount === this.minHoldFrames) {
        this.appendSignToSentence(activeLabel);
      }
    } else {
      this.lastStableSign = activeLabel;
      this.stableSignHoldCount = 1;
    }
  }

  appendSignToSentence(sign) {
    if (sign === "Unknown gesture") return;

    // If sign is a full word, add space around it
    if (sign.length > 1) {
      if (this.currentSentence && !this.currentSentence.endsWith(" ")) {
        this.currentSentence += " ";
      }
      this.currentSentence += sign + " ";
    } else {
      // Single letter: append directly
      this.currentSentence += sign;
    }

    this.updateSentenceDisplay();

    if (this.autoSpeakEnabled) {
      this.speak(sign);
    }
  }

  updateSentenceDisplay() {
    if (this.dom.sentenceBox) {
      this.dom.sentenceBox.textContent = this.currentSentence || "Recognized speech will appear here...";
    }
  }
}

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
  window.recognitionApp = new GestureRecognitionController();
});
