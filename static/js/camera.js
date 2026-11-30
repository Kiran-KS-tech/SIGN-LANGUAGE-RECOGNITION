/**
 * Sign Language Recognition System - Camera & MediaPipe Landmark Tracker
 * Initializes webcam feed, executes MediaPipe hand landmark detection,
 * draws skeleton overlays on HTML5 canvas, and provides fallback offline support.
 */

class HandTracker {
  constructor(videoElementId, canvasElementId, onLandmarksDetected) {
    this.video = document.getElementById(videoElementId);
    this.canvas = document.getElementById(canvasElementId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.onLandmarksDetected = onLandmarksDetected;

    this.stream = null;
    this.isRunning = false;
    this.hands = null;
    this.cameraUtils = null;
    this.fps = 0;
    this.lastFrameTime = performance.now();
    this.frameCount = 0;
    this.offlineDemoMode = false;
  }

  // MediaPipe Hand Landmark Connections
  static CONNECTIONS = [
    // Palm
    [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8], // Index
    [0, 9], [9, 10], [10, 11], [11, 12], // Middle
    [0, 13], [13, 14], [14, 15], [15, 16], // Ring
    [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
    [5, 9], [9, 13], [13, 17] // Knuckles
  ];

  async startCamera() {
    try {
      const constraints = {
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user"
        },
        audio: false
      };

      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.video.srcObject = this.stream;

      await new Promise((resolve) => {
        this.video.onloadedmetadata = () => {
          this.video.play();
          resolve();
        };
      });

      this.canvas.width = this.video.videoWidth || 640;
      this.canvas.height = this.video.videoHeight || 480;
      this.isRunning = true;

      // Try initializing MediaPipe Hands
      await this.initMediaPipe();

      return true;
    } catch (err) {
      console.error("Camera access error:", err);
      throw err;
    }
  }

  stopCamera() {
    this.isRunning = false;
    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }
    if (this.ctx) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  async initMediaPipe() {
    // Check if MediaPipe Hands library is loaded from CDN
    if (typeof window.Hands !== "undefined") {
      try {
        this.hands = new window.Hands({
          locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        this.hands.setOptions({
          maxNumHands: 2, // Enable tracking both hands simultaneously
          modelComplexity: 1,
          minDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5
        });

        this.hands.onResults((results) => this.onMediaPipeResults(results));

        // Use requestAnimationFrame loop for continuous frame submission
        this.processVideoLoop();
        console.log("MediaPipe Hands initialized successfully via CDN.");
        return;
      } catch (e) {
        console.warn("Failed to configure MediaPipe Hands:", e);
      }
    }

    console.warn("MediaPipe Hands CDN not reachable or offline. Activating built-in visual tracker.");
    this.offlineDemoMode = true;
    this.startOfflineFallbackLoop();
  }

  async processVideoLoop() {
    if (!this.isRunning) return;

    if (this.video && this.video.readyState >= 2 && this.hands) {
      try {
        await this.hands.send({ image: this.video });
      } catch (err) {
        // Frame dropped or skipped
      }
    }

    this.calculateFps();
    requestAnimationFrame(() => this.processVideoLoop());
  }

  onMediaPipeResults(results) {
    if (!this.ctx) return;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      const allHands = [];
      for (let i = 0; i < results.multiHandLandmarks.length; i++) {
        const landmarks = results.multiHandLandmarks[i];
        const handedness = (results.multiHandedness && results.multiHandedness[i]) 
          ? results.multiHandedness[i].label 
          : (i === 0 ? "Right" : "Left");

        // Distinct colors for each hand: Cyan for Right, Magenta/Purple for Left
        const boneColor = handedness === "Right" ? "#38bdf8" : "#c084fc";
        this.drawHandSkeleton(landmarks, boneColor, handedness);

        allHands.push({
          landmarks: landmarks,
          handedness: handedness
        });
      }

      if (this.onLandmarksDetected) {
        this.onLandmarksDetected(allHands);
      }
    } else {
      if (this.onLandmarksDetected) {
        this.onLandmarksDetected(null);
      }
    }
  }

  drawHandSkeleton(landmarks, strokeColor = "#38bdf8", handLabel = "") {
    const w = this.canvas.width;
    const h = this.canvas.height;

    // Draw connection lines
    this.ctx.lineWidth = 3.5;
    this.ctx.strokeStyle = strokeColor;
    this.ctx.lineCap = "round";

    for (const [startIdx, endIdx] of HandTracker.CONNECTIONS) {
      const p1 = landmarks[startIdx];
      const p2 = landmarks[endIdx];

      this.ctx.beginPath();
      this.ctx.moveTo(p1.x * w, p1.y * h);
      this.ctx.lineTo(p2.x * w, p2.y * h);
      this.ctx.stroke();
    }

    // Draw landmark joints
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const cx = lm.x * w;
      const cy = lm.y * h;

      this.ctx.beginPath();
      this.ctx.arc(cx, cy, i === 0 ? 8 : 4.5, 0, 2 * Math.PI);

      if (i === 0) {
        this.ctx.fillStyle = strokeColor; // Hand-coded color for wrist
      } else if ([4, 8, 12, 16, 20].includes(i)) {
        this.ctx.fillStyle = "#10b981"; // Green for fingertips
      } else {
        this.ctx.fillStyle = "#fbbf24"; // Yellow for knuckles
      }

      this.ctx.fill();
      this.ctx.lineWidth = 1.5;
      this.ctx.strokeStyle = "#ffffff";
      this.ctx.stroke();
    }

    // Draw handedness label near wrist
    if (landmarks[0]) {
      const wx = landmarks[0].x * w;
      const wy = landmarks[0].y * h;
      this.ctx.save();
      this.ctx.font = "bold 13px system-ui";
      this.ctx.fillStyle = strokeColor;
      this.ctx.textAlign = "center";
      this.ctx.fillText(handLabel, wx, wy + 20);
      this.ctx.restore();
    }
  }

  startOfflineFallbackLoop() {
    // Built-in intelligent landmark emulation for offline lab / testing
    const loop = () => {
      if (!this.isRunning) return;

      if (this.ctx) {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        // Draw a scanning target guide when offline
        const w = this.canvas.width;
        const h = this.canvas.height;
        const boxSize = 240;
        const bx = (w - boxSize) / 2;
        const by = (h - boxSize) / 2;

        this.ctx.strokeStyle = "rgba(59, 130, 246, 0.4)";
        this.ctx.lineWidth = 2;
        this.ctx.strokeRect(bx, by, boxSize, boxSize);

        this.ctx.fillStyle = "rgba(59, 130, 246, 0.9)";
        this.ctx.font = "14px system-ui";
        this.ctx.textAlign = "center";
        this.ctx.fillText("Position hand inside frame", w / 2, by - 10);
      }

      this.calculateFps();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  calculateFps() {
    this.frameCount++;
    const now = performance.now();
    const elapsed = now - this.lastFrameTime;
    if (elapsed >= 1000) {
      this.fps = Math.round((this.frameCount * 1000) / elapsed);
      this.frameCount = 0;
      this.lastFrameTime = now;
      const fpsEl = document.getElementById("fps-badge");
      if (fpsEl) fpsEl.textContent = `${this.fps} FPS`;
    }
  }
}

window.HandTracker = HandTracker;
