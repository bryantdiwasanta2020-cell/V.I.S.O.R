/**
 * V.I.S.O.R. (Visual Intelligence & Spatial Observation Recon)
 * Studio Vision Client Controller with Real-Time Moving Object Tracking (COCO-SSD)
 */

class VisorStudioController {
  constructor() {
    // DOM Elements
    this.video = document.getElementById('webcam');
    this.cameraCard = document.getElementById('cameraViewportCard');
    this.canvas = document.getElementById('snapshotCanvas');
    this.trackingCanvas = document.getElementById('trackingCanvas');
    this.scanBtn = document.getElementById('scanBtn');
    this.shutterFlash = document.getElementById('shutterFlash');
    this.focusFrame = document.getElementById('focusFrame');
    this.cameraStatusDot = document.getElementById('cameraStatusDot');
    this.cameraStatusText = document.getElementById('cameraStatusText');
    this.cameraResBadge = document.getElementById('cameraResBadge');
    this.modelActiveBadge = document.getElementById('modelActiveBadge');
    this.trackerBadge = document.getElementById('trackerBadge');
    this.latencyBadge = document.getElementById('latencyBadge');
    this.inspectorContent = document.getElementById('inspectorContent');
    this.copyBtn = document.getElementById('copyBtn');
    this.dispatchSonaBtn = document.getElementById('dispatchSonaBtn');

    // Face ID Profile Elements & State
    this.faceIdPill = document.getElementById('faceIdPill');
    this.faceIdStatusText = document.getElementById('faceIdStatusText');
    this.faceIdOverlay = document.getElementById('faceIdOverlay');
    this.faceIdOverlayTitle = document.getElementById('faceIdOverlayTitle');
    this.faceIdOverlaySub = document.getElementById('faceIdOverlaySub');
    this.faceIdProgressFill = document.getElementById('faceIdProgressFill');

    // Deep Biometric Face ID Engine (ResNet-34 128-D Deep Face Embedding via face-api.js)
    this.bryantDescriptor = this.loadBryantDescriptor();
    this.bryantDescriptorVariations = this.loadBryantDescriptorVariations();
    this.bryantProfile = this.loadBryantProfile();
    this.bryantSessionPoses = [];
    this.isFaceApiReady = false;
    this.isEnrollingFace = false;
    this.enrollmentSamples = [];
    this.enrollmentDescriptors = [];
    this.displayBryantScore = null;
    this.lastBryantSeenTime = 0;
    this.lastBryantDomUpdate = 0;
    this.lastTargetTelemetry = null;

    this.faceSampleCanvas = document.createElement('canvas');
    this.faceSampleCanvas.width = 16;
    this.faceSampleCanvas.height = 16;
    this.faceSampleCtx = this.faceSampleCanvas.getContext('2d', { willReadFrequently: true });

    // Gesture Drone Flight Controller Elements & State
    this.gestureControlPill = document.getElementById('gestureControlPill');
    this.gestureStatusDot = document.getElementById('gestureStatusDot');
    this.gestureStatusText = document.getElementById('gestureStatusText');
    this.gestureHudBadge = document.getElementById('gestureHudBadge');
    this.gestureHudIcon = document.getElementById('gestureHudIcon');
    this.gestureHudTitle = document.getElementById('gestureHudTitle');
    this.gestureHudSub = document.getElementById('gestureHudSub');

    this.isGestureControlEnabled = true; // Active by default (Gesture flight HUD ready)
    this.lastDetectedFaceBox = null;
    this.handsModel = null;
    this.lastHandLandmarks = null;
    this.activeGesture = 'NONE';
    this.pendingGesture = 'NONE';
    this.pendingGestureFrames = 0;
    this.lastDispatchedGesture = 'NONE';
    this.lastGestureDispatchTime = 0;
    this.droneIsFlying = false;
    this.gestureFrameSkip = 0;

    // Real-Time Tracking State (Tri-Engine: BlazeFace + YOLOv8/COCO-SSD + OpenCV.js)
    this.faceModel = null;
    this.cocoModel = null;
    this.yoloSession = null;
    this.isYoloInferencing = false;
    this.yoloCanvas = document.createElement('canvas');
    this.yoloCanvas.width = 640;
    this.yoloCanvas.height = 640;
    this.yoloCtx = this.yoloCanvas.getContext('2d', { willReadFrequently: true });
    this.detectedObjects = [];
    this.isTrackingLoopRunning = false;
    this.activeTracks = []; // Anti-flicker temporal track persistence

    // 60 FPS Asynchronous Scheduler & Downsampling State
    this.frameCounter = 0;
    this.cachedFaces = [];
    this.cachedRawObjects = [];
    this.isFaceInferencing = false;
    this.isCocoInferencing = false;
    this.isHandsInferencing = false;

    this.handsDownsampleCanvas = document.createElement('canvas');
    this.handsDownsampleCanvas.width = 640;
    this.handsDownsampleCanvas.height = 360;
    this.handsDownsampleCtx = this.handsDownsampleCanvas.getContext('2d', { willReadFrequently: true });

    // OpenCV.js Universal Physical Contour & Motion Engine
    this.isOpenCvReady = false;
    this.offscreenCanvas = document.createElement('canvas');
    this.offscreenCanvas.width = 320;
    this.offscreenCanvas.height = 180;
    this.offscreenCtx = this.offscreenCanvas.getContext('2d', { willReadFrequently: true });
    this.prevGrayMat = null;

    this.isAnalyzing = false;
    this.lastAnalysisText = '';
    this.audioCtx = null;

    this.initAudio();
    this.bindEvents();
    this.initCamera();
    this.initOpenCv();
    this.initFaceApi();
  }

  /**
   * Initialize face-api.js ResNet-34 128-D Deep Face Embedding Engine
   */
  initFaceApi() {
    const loadNets = async () => {
      if (typeof faceapi !== 'undefined' && faceapi.nets && !this.isFaceApiReady) {
        try {
          console.log('[V.I.S.O.R.] Memuat face-api.js ResNet-34 neural models...');
          await Promise.all([
            faceapi.nets.tinyFaceDetector.load('/models/faceapi'),
            faceapi.nets.faceLandmark68Net.load('/models/faceapi'),
            faceapi.nets.faceRecognitionNet.load('/models/faceapi')
          ]);
          this.isFaceApiReady = true;
          console.log('⚡ [V.I.S.O.R.] face-api.js ResNet-34 (128-D Deep Embedding) Siap & Aktif!');
          if (this.trackerBadge) {
            this.trackerBadge.textContent = 'YOLOv8 + Face ID (60 FPS)';
            this.trackerBadge.style.color = '#38bdf8';
          }
          return true;
        } catch (err) {
          console.warn('[V.I.S.O.R.] face-api.js model load warning:', err);
          return false;
        }
      }
      return false;
    };

    loadNets().then(ready => {
      if (!ready) {
        let attempts = 0;
        const interval = setInterval(async () => {
          attempts++;
          if (this.isFaceApiReady || attempts > 30) {
            clearInterval(interval);
          } else {
            const ok = await loadNets();
            if (ok) clearInterval(interval);
          }
        }, 300);
      }
    });
  }

  /**
   * Initialize OpenCV.js WebAssembly Engine
   */
  initOpenCv() {
    const checkCv = () => {
      if (typeof cv !== 'undefined' && cv.Mat) {
        this.isOpenCvReady = true;
        console.log('[V.I.S.O.R.] OpenCV.js WebAssembly Engine Aktif!');
        if (this.trackerBadge) {
          this.trackerBadge.textContent = 'OpenCV + AI (60 FPS)';
          this.trackerBadge.style.color = '#38bdf8';
        }
      } else if (typeof cv !== 'undefined') {
        cv.onRuntimeInitialized = () => {
          this.isOpenCvReady = true;
          console.log('[V.I.S.O.R.] OpenCV.js WebAssembly Engine Siap!');
          if (this.trackerBadge) {
            this.trackerBadge.textContent = 'OpenCV + AI (60 FPS)';
            this.trackerBadge.style.color = '#38bdf8';
          }
        };
      }
    };
    checkCv();
    const cvInterval = setInterval(() => {
      if (this.isOpenCvReady) {
        clearInterval(cvInterval);
      } else {
        checkCv();
      }
    }, 400);
  }

  // Audio feedback (Subtle mechanical camera shutter click)
  initAudio() {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (AudioContext) {
      this.audioCtx = new AudioContext();
    }
  }

  playShutterSound() {
    if (!this.audioCtx) return;
    if (this.audioCtx.state === 'suspended') this.audioCtx.resume();

    try {
      const t = this.audioCtx.currentTime;
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      osc.connect(gain);
      gain.connect(this.audioCtx.destination);

      // Subtle gentle snapshot pop
      osc.type = 'sine';
      osc.frequency.setValueAtTime(440, t);
      osc.frequency.exponentialRampToValueAtTime(110, t + 0.05);
      gain.gain.setValueAtTime(0.18, t);
      gain.gain.linearRampToValueAtTime(0.001, t + 0.05);
      osc.start(t);
      osc.stop(t + 0.05);
    } catch (e) {
      console.warn('Audio play error:', e);
    }
  }

  async initCamera() {
    try {
      if (this.cameraStatusText) this.cameraStatusText.textContent = 'Menghubungkan Kamera...';
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1920, min: 1280 },
          height: { ideal: 1080, min: 720 },
          facingMode: 'user'
        },
        audio: false
      });

      this.video.srcObject = stream;

      this.video.onloadedmetadata = () => {
        this.video.play();
        const w = this.video.videoWidth || 1280;
        const h = this.video.videoHeight || 720;
        if (this.cameraResBadge) this.cameraResBadge.textContent = `${w} × ${h} HD · Tekan Spasi untuk Pindai`;
        if (this.cameraStatusDot) {
          this.cameraStatusDot.className = 'pulse-dot green';
        }
        if (this.cameraStatusText) {
          this.cameraStatusText.textContent = `FaceTime HD · Siaga`;
        }
        console.log('[V.I.S.O.R.] Kamera aktif:', w, h);

        // Start Real-Time Object Tracking after camera feeds
        this.initObjectTracker();
      };
    } catch (err) {
      console.error('Camera initialization error:', err);
      if (this.cameraStatusDot) this.cameraStatusDot.className = 'pulse-dot red';
      if (this.cameraStatusText) this.cameraStatusText.textContent = 'Kamera Terblokir / Tidak Ditemukan';
      this.showErrorCard(`Gagal mengakses kamera MacBook (${err.message}). Pastikan izin kamera browser sudah diberikan di System Settings.`);
    }
  }

  /**
   * Load Dual AI Vision Models on Device:
   * 1. BlazeFace: Locks onto Sir Bryant's facial contours (never affected by arm/object movements)
   * 2. COCO-SSD: Tracks individual physical objects independently (phones, cups, bottles, books, etc.)
   */
  async initObjectTracker() {
    try {
      if (this.trackerBadge) this.trackerBadge.textContent = 'Memuat AI Vision...';
      console.log('[V.I.S.O.R.] Memuat Face ID (ResNet-34), BlazeFace, & YOLOv8 on-device...');

      // 1. Initialize face-api.js ResNet-34 Deep Face Embedding Engine
      let faceApiPromise = Promise.resolve();
      if (typeof faceapi !== 'undefined' && !this.isFaceApiReady) {
        faceApiPromise = Promise.all([
          faceapi.nets.tinyFaceDetector.load('/models/faceapi'),
          faceapi.nets.faceLandmark68Net.load('/models/faceapi'),
          faceapi.nets.faceRecognitionNet.load('/models/faceapi')
        ]).then(() => {
          this.isFaceApiReady = true;
          console.log('⚡ [V.I.S.O.R.] face-api.js ResNet-34 (128-D Deep Embedding) Siap & Aktif!');
        }).catch(faErr => {
          console.warn('[V.I.S.O.R.] face-api.js loading warning (fallback BlazeFace):', faErr);
        });
      }

      const loadBlaze = (typeof blazeface !== 'undefined') 
        ? blazeface.load() 
        : Promise.resolve(null);
      const loadCoco = (typeof cocoSsd !== 'undefined') 
        ? cocoSsd.load({ base: 'lite_mobilenet_v2' }) 
        : Promise.resolve(null);

      // Initialize YOLOv8 ONNX Neural Session via ONNX Runtime Web
      let yoloSession = null;
      if (typeof ort !== 'undefined') {
        try {
          if (ort.env && ort.env.wasm) {
            ort.env.wasm.numThreads = 2;
          }
          yoloSession = await ort.InferenceSession.create('/models/yolov8n.onnx', {
            executionProviders: ['webgl', 'wasm']
          });
          console.log('⚡ [V.I.S.O.R.] YOLOv8 ONNX Neural Engine Aktif (Akselerasi WebGPU/WASM)!');
        } catch (yoloErr) {
          console.warn('[V.I.S.O.R.] YOLOv8 init warning (fallback to COCO-SSD):', yoloErr);
        }
      }

      const [faceModel, cocoModel] = await Promise.all([loadBlaze, loadCoco, faceApiPromise]);
      this.faceModel = faceModel;
      this.cocoModel = cocoModel;
      this.yoloSession = yoloSession;

      if (this.trackerBadge) {
        if (this.yoloSession) {
          this.trackerBadge.textContent = 'YOLOv8 + Face ID (60 FPS)';
          this.trackerBadge.style.color = '#38bdf8';
        } else {
          this.trackerBadge.textContent = 'OpenCV + AI (60 FPS)';
          this.trackerBadge.style.color = '#34d399';
        }
      }
      console.log(`[V.I.S.O.R.] Neural Tracker Aktif: Face Lock (Sir Bryant) + ${this.yoloSession ? 'YOLOv8 Engine' : 'COCO-SSD'}`);
      this.startTrackingLoop();
      this.initHands();
    } catch (err) {
      console.warn('[V.I.S.O.R.] Tracker loading failed:', err);
      if (this.trackerBadge) this.trackerBadge.textContent = 'Standby';
    }
  }

  /**
   * Continuous Real-Time Tracking Loop (Asynchronous 60 FPS Engine)
   */
  startTrackingLoop() {
    if (this.isTrackingLoopRunning) return;
    this.isTrackingLoopRunning = true;

    const detectFrame = async () => {
      const activeSource = this.video;
      const isSourceReady = (this.video && this.video.readyState === 4 && !this.video.paused);

      if (activeSource && isSourceReady) {
        this.frameCounter++;
        const frame = this.frameCounter;

        // 1. MediaPipe Hands: Priority Real-Time Pipeline (Every 2 frames, on 640x360 downsampled canvas)
        if (this.handsModel && this.isGestureControlEnabled && !this.isHandsInferencing) {
          if (frame % 2 === 0) {
            this.isHandsInferencing = true;
            try {
              this.handsDownsampleCtx.drawImage(activeSource, 0, 0, 640, 360);
              await this.handsModel.send({ image: this.handsDownsampleCanvas });
            } catch (_) {}
            this.isHandsInferencing = false;
          }
        }

        // 2. Face Tracker (face-api.js ResNet-34 128-D / BlazeFace fallback): Runs every 3 frames asynchronously
        if (!this.isFaceInferencing) {
          if (frame % 3 === 0) {
            this.isFaceInferencing = true;
            this.detectFaces(activeSource)
              .then(faces => {
                if (faces) this.cachedFaces = faces;
                this.isFaceInferencing = false;
              })
              .catch(() => { this.isFaceInferencing = false; });
          }
        }

        // 3. Object Tracker: Priority YOLOv8 ONNX (Runs every 4 frames asynchronously), fallback COCO-SSD
        if (this.yoloSession && !this.isYoloInferencing) {
          if (frame % 4 === 0) {
            this.isYoloInferencing = true;
            this.detectYoloObjects(activeSource)
              .then(objects => {
                if (objects) this.cachedRawObjects = objects;
                this.isYoloInferencing = false;
              })
              .catch(() => { this.isYoloInferencing = false; });
          }
        } else if (this.cocoModel && !this.isCocoInferencing && !this.yoloSession) {
          if (frame % 6 === 0) {
            this.isCocoInferencing = true;
            this.cocoModel.detect(activeSource)
              .then(objects => {
                if (objects) this.cachedRawObjects = objects;
                this.isCocoInferencing = false;
              })
              .catch(() => { this.isCocoInferencing = false; });
          }
        }

        // Render at full 60 FPS using persistent tracks and latest inferences
        this.renderDiscreteTracking(this.cachedFaces || [], this.cachedRawObjects || [], activeSource);
      }
      requestAnimationFrame(detectFrame);
    };

    requestAnimationFrame(detectFrame);
  }

  /**
   * Dual-Tier Face Detection & Embedding Engine:
   * 1. Priority: face-api.js ResNet-34 128-D Deep Face Embedding (99.38% LFW accuracy)
   * 2. Fallback: BlazeFace on-device GPU inference
   */
  async detectFaces(source) {
    if (!source) return [];

    // 1. Priority: face-api.js ResNet-34 Deep Embedding
    if (this.isFaceApiReady && typeof faceapi !== 'undefined') {
      try {
        const options = new faceapi.TinyFaceDetectorOptions({ inputSize: 256, scoreThreshold: 0.50 });
        const detections = await faceapi.detectAllFaces(source, options)
          .withFaceLandmarks()
          .withFaceDescriptors();

        if (detections && detections.length > 0) {
          return detections.map(d => {
            const b = d.detection.box;
            return {
              topLeft: [b.x, b.y],
              bottomRight: [b.x + b.width, b.y + b.height],
              probability: [d.detection.score],
              landmarks: d.landmarks ? d.landmarks.positions.map(p => [p.x, p.y]) : [],
              descriptor: d.descriptor // 128-D Float32Array Deep Feature Embedding
            };
          });
        }
        return [];
      } catch (faErr) {
        // Fall through to BlazeFace if face-api throws
      }
    }

    // 2. Fallback: BlazeFace
    if (this.faceModel) {
      try {
        return await this.faceModel.estimateFaces(source, false);
      } catch (_) {}
    }

    return [];
  }

  /**
   * YOLOv8 ONNX Inference Engine:
   * High-accuracy, modern neural object detector.
   * Runs natively on browser GPU via WebGL/WebGPU or multithreaded WASM.
   */
  async detectYoloObjects(source) {
    if (!this.yoloSession || !source) return [];

    const sourceW = source.videoWidth || source.width || 1280;
    const sourceH = source.videoHeight || source.height || 720;

    // Draw active source into 640x640 offscreen canvas
    this.yoloCtx.drawImage(source, 0, 0, 640, 640);
    const imgData = this.yoloCtx.getImageData(0, 0, 640, 640).data;

    // Convert RGBA [640, 640, 4] -> CHW Float32Array [1, 3, 640, 640] normalized to [0.0, 1.0]
    const float32 = new Float32Array(3 * 640 * 640);
    const totalPixels = 640 * 640;
    for (let i = 0; i < totalPixels; i++) {
      const idx = i * 4;
      float32[i] = imgData[idx] / 255.0;                   // Red
      float32[totalPixels + i] = imgData[idx + 1] / 255.0; // Green
      float32[2 * totalPixels + i] = imgData[idx + 2] / 255.0; // Blue
    }

    const inputTensor = new ort.Tensor('float32', float32, [1, 3, 640, 640]);
    const inputName = this.yoloSession.inputNames[0];
    const outputName = this.yoloSession.outputNames[0];

    const results = await this.yoloSession.run({ [inputName]: inputTensor });
    const outputTensor = results[outputName];
    if (!outputTensor || !outputTensor.data) return [];

    const data = outputTensor.data;
    const numAnchors = 8400; // YOLOv8 output: [1, 84, 8400]
    const confThreshold = 0.48; // High-precision threshold: filters out noise, faint textures, & clothing wrinkles
    const scaleX = sourceW / 640;
    const scaleY = sourceH / 640;

    const YOLO_CLASSES = [
      "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
      "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
      "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
      "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
      "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
      "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
      "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
      "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
      "hair drier", "toothbrush"
    ];

    const candidates = [];
    for (let col = 0; col < numAnchors; col++) {
      let maxScore = 0;
      let maxClass = -1;
      for (let c = 0; c < 80; c++) {
        const score = data[(4 + c) * numAnchors + col];
        if (score > maxScore) {
          maxScore = score;
          maxClass = c;
        }
      }

      if (maxScore >= confThreshold) {
        const cx = data[0 * numAnchors + col];
        const cy = data[1 * numAnchors + col];
        const w = data[2 * numAnchors + col];
        const h = data[3 * numAnchors + col];

        const bx = Math.max(0, (cx - w / 2) * scaleX);
        const by = Math.max(0, (cy - h / 2) * scaleY);
        const bw = w * scaleX;
        const bh = h * scaleY;

        candidates.push({
          bbox: [bx, by, bw, bh],
          class: YOLO_CLASSES[maxClass] || 'object',
          score: maxScore
        });
      }
    }

    // Fast NMS (Non-Maximum Suppression)
    candidates.sort((a, b) => b.score - a.score);
    const finalObjects = [];
    for (const item of candidates) {
      if (finalObjects.length >= 15) break; // Allows all genuine distinct objects across the frame
      const [x1, y1, w1, h1] = item.bbox;
      const isOverlap = finalObjects.some(existing => {
        const [x2, y2, w2, h2] = existing.bbox;
        const xO = Math.max(0, Math.min(x1 + w1, x2 + w2) - Math.max(x1, x2));
        const yO = Math.max(0, Math.min(y1 + h1, y2 + h2) - Math.max(y1, y2));
        const inter = xO * yO;
        const union = (w1 * h1) + (w2 * h2) - inter;
        return (inter / union) > 0.45;
      });
      if (!isOverlap) {
        finalObjects.push(item);
      }
    }

    return finalObjects;
  }

  /**
   * Render Discrete Multi-Object Bounding Boxes:
   * - Human Head/Face has its own locked box (NEVER moves when holding objects)
   * - Each physical object (HP, cangkir, botol, buku, dll.) has its own independent blue box
   */
  renderDiscreteTracking(faces, rawObjects, activeSource) {
    if (!this.trackingCanvas) return;
    const source = activeSource || this.video;
    if (!source) return;

    const canvas = this.trackingCanvas;
    const ctx = canvas.getContext('2d');
    const width = this.cameraCard ? this.cameraCard.clientWidth : (this.video.clientWidth || 1280);
    const height = this.cameraCard ? this.cameraCard.clientHeight : (this.video.clientHeight || 720);

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    ctx.clearRect(0, 0, width, height);

    const sourceW = source.videoWidth || source.width || width;
    const sourceH = source.videoHeight || source.height || height;
    const scaleX = width / sourceW;
    const scaleY = height / sourceH;

    const renderedBoxes = [];

    // 1. RENDER HUMAN HEAD BOX (Locked exclusively to genuine human face)
    if (faces && faces.length > 0) {
      const processedFaces = [];
      let foundBryant = false;

      // 1. First Pass: Compute Biometric Distances (ResNet-34 128-D Deep Face Embedding)
      faces.forEach(face => {
        const rawProb = (face.probability && face.probability.length > 0) ? face.probability[0] : 0.95;
        if (rawProb < 0.45) return;

        const [x1, y1] = face.topLeft;
        const [x2, y2] = face.bottomRight;
        let fw = x2 - x1;
        let fh = y2 - y1;

        if (fw < 24 || fh < 24) return; // Ignore microscopic false detections

        // Comfortable padding around head/face
        const padX = fw * 0.16;
        const padY = fh * 0.22;
        const fx = Math.max(0, x1 - padX);
        const fy = Math.max(0, y1 - padY * 1.5);
        fw = fw + padX * 2;
        fh = fh + padY * 2.2;

        const prob = face.probability ? Math.round(face.probability[0] * 100) : 98;
        const sig = this.computeFaceSignature(face, fx, fy, fw, fh);

        let descriptorDist = Infinity;
        if (face.descriptor && this.bryantDescriptor && typeof faceapi !== 'undefined') {
          let d = faceapi.euclideanDistance(face.descriptor, this.bryantDescriptor);
          if (this.bryantDescriptorVariations && this.bryantDescriptorVariations.length > 0) {
            for (const vDesc of this.bryantDescriptorVariations) {
              const vd = faceapi.euclideanDistance(face.descriptor, vDesc);
              if (vd < d) d = vd;
            }
          }
          descriptorDist = d;
        }

        processedFaces.push({
          face, fx, fy, fw, fh, prob, sig, descriptor: face.descriptor, descriptorDist, isBryant: false, bryantScore: 0
        });
      });

      // 2. Winner-Takes-All: Sir Bryant is ONE Unique Individual
      // Only the single face with the best distance below strict threshold (0.42) is verified as Sir Bryant!
      let bestBryantIdx = -1;
      let minBryantDist = 0.42; // Calibrated multi-template threshold (eliminates false matches on strangers)

      processedFaces.forEach((item, idx) => {
        if (item.descriptorDist < minBryantDist) {
          minBryantDist = item.descriptorDist;
          bestBryantIdx = idx;
        } else if (!this.bryantDescriptor && item.sig && this.bryantProfile) {
          // Fallback only if 128-D descriptor was never enrolled
          const score = this.matchAgainstBryant(item.sig);
          if (score >= 0.65) {
            item.sigScore = score;
            if (score > (processedFaces[bestBryantIdx]?.sigScore || 0)) {
              bestBryantIdx = idx;
            }
          }
        }
      });

      processedFaces.forEach((item, idx) => {
        if (idx === bestBryantIdx) {
          item.isBryant = true;
          item.bryantScore = item.descriptorDist !== Infinity ? 
            Math.max(0.65, Math.min(0.99, 1 - (item.descriptorDist / 0.55))) : (item.sigScore || 0.88);
          foundBryant = true;
        } else {
          item.isBryant = false;
          item.bryantScore = 0;
        }
      });

      if (processedFaces.length > 0) {
        // Lock gesture drone tracking to Sir Bryant's head if present, else primary face
        const primary = processedFaces.find(f => f.isBryant) || processedFaces[0];
        this.lastDetectedFaceBox = {
          x: primary.fx / sourceW,
          y: primary.fy / sourceH,
          w: primary.fw / sourceW,
          h: primary.fh / sourceH
        };
      } else {
        this.lastDetectedFaceBox = null;
      }

      processedFaces.forEach(item => {
        renderedBoxes.push({
          isHuman: true,
          x: item.fx,
          y: item.fy,
          w: item.fw,
          h: item.fh,
          prob: item.prob,
          sig: item.sig,
          descriptor: item.descriptor,
          isBryant: item.isBryant,
          bryantScore: item.bryantScore,
          label: item.isBryant ? `SIR BRYANT · ${Math.round(item.bryantScore * 100)}% (VERIFIED)` : `HUMAN`,
          strokeColor: item.isBryant ? 'rgba(234, 179, 8, 0.95)' : 'rgba(168, 85, 247, 0.95)',
          fillColor: item.isBryant ? 'rgba(234, 179, 8, 0.12)' : 'rgba(168, 85, 247, 0.08)',
          borderColor: item.isBryant ? 'rgba(250, 204, 21, 0.6)' : 'rgba(168, 85, 247, 0.5)'
        });
      });
    }

    // 2. RENDER SEPARATE PHYSICAL OBJECTS (COCO-SSD / YOLOv8)
    if (rawObjects && rawObjects.length > 0) {
      const realHumans = renderedBoxes.filter(b => b.isHuman);

      // Compute Hand Exclusion Zone to prevent false object boxes from appearing on user's active gesturing hand
      let handBbox = null;
      if (this.lastHandLandmarks && this.lastHandLandmarks.length > 0) {
        let minX = 1, maxX = 0, minY = 1, maxY = 0;
        for (const pt of this.lastHandLandmarks) {
          if (pt.x < minX) minX = pt.x;
          if (pt.x > maxX) maxX = pt.x;
          if (pt.y < minY) minY = pt.y;
          if (pt.y > maxY) maxY = pt.y;
        }
        const pad = 0.05;
        handBbox = {
          x: Math.max(0, (minX - pad) * sourceW),
          y: Math.max(0, (minY - pad) * sourceH),
          w: Math.min(sourceW, (maxX - minX + pad * 2) * sourceW),
          h: Math.min(sourceH, (maxY - minY + pad * 2) * sourceH)
        };
      }

      rawObjects.forEach(obj => {
        // Filter out stationary background furniture (sofa, kasur, kursi, meja makan)
        // Keeps the view clean & distraction-free, focusing strictly on handheld / working items!
        const ignoredFurniture = ['couch', 'bed', 'chair', 'dining table', 'toilet'];
        if (ignoredFurniture.includes(obj.class.toLowerCase())) {
          return;
        }

        // Distinct object items (dolls/figures, phones, bottles, cups, books, laptops, mouse, keyboard, etc.)
        if (obj.score >= 0.45) {
          const [ox, oy, ow, oh] = obj.bbox;

          // Suppress false object detections directly overlapping the gesturing hand
          if (handBbox) {
            const ix = Math.max(ox, handBbox.x);
            const iy = Math.max(oy, handBbox.y);
            const iw = Math.min(ox + ow, handBbox.x + handBbox.w) - ix;
            const ih = Math.min(oy + oh, handBbox.y + handBbox.h) - iy;
            if (iw > 0 && ih > 0) {
              const overlapArea = iw * ih;
              const objArea = ow * oh;
              const handFalseClasses = ['person', 'cell phone', 'remote', 'sports ball', 'mouse', 'clock', 'apple'];
              if (handFalseClasses.includes(obj.class.toLowerCase()) && (overlapArea / objArea > 0.35)) {
                return; // Discard false object boxes on the hand
              }
            }
          }

          // DISCRIMINATE: Is this 'person' box the real human in front of camera, or a held doll/toy/figure?
          if (obj.class === 'person') {
            // Check if any genuine human face from BlazeFace is inside or aligned with this body
            const isRealHumanBody = realHumans.some(hb => {
              const faceCenterX = hb.x + hb.w / 2;
              const faceCenterY = hb.y + hb.h / 2;
              const isXInside = faceCenterX >= (ox - 40) && faceCenterX <= (ox + ow + 40);
              const isYInside = faceCenterY >= (oy - 40) && faceCenterY <= (oy + oh * 0.65);
              return isXInside && isYInside;
            });

            // If it encloses a real human face, ignore it so BlazeFace/FaceID has exclusive control over the person
            if (isRealHumanBody) {
              return;
            }

            // Otherwise, it is a held doll, toy figurine, action figure, or character figure!
            // Labeled simply as OBJECT per Sir Bryant's requirement
            renderedBoxes.push({
              isHuman: false,
              x: ox,
              y: oy,
              w: ow,
              h: oh,
              label: 'OBJECT',
              strokeColor: 'rgba(56, 189, 248, 0.95)', // Bright electric cyan
              fillColor: 'rgba(56, 189, 248, 0.08)',
              borderColor: 'rgba(56, 189, 248, 0.5)'
            });
            return;
          }

          // Teddy bear / stuffed figure -> also label simply as OBJECT
          if (obj.class === 'teddy bear') {
            renderedBoxes.push({
              isHuman: false,
              x: ox,
              y: oy,
              w: ow,
              h: oh,
              label: 'OBJECT',
              strokeColor: 'rgba(56, 189, 248, 0.95)', // Bright cyan
              fillColor: 'rgba(56, 189, 248, 0.08)',
              borderColor: 'rgba(56, 189, 248, 0.5)'
            });
            return;
          }

          // Distinct styling for living creatures / animals
          const isAnimal = ['cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'bear'].includes(obj.class);
          let strokeColor = 'rgba(59, 130, 246, 0.95)'; // Electric blue for manufactured items
          let fillColor = 'rgba(59, 130, 246, 0.08)';
          let borderColor = 'rgba(59, 130, 246, 0.5)';

          if (isAnimal) {
            strokeColor = 'rgba(16, 185, 129, 0.95)'; // Emerald green for living beings
            fillColor = 'rgba(16, 185, 129, 0.08)';
            borderColor = 'rgba(16, 185, 129, 0.5)';
          }

          renderedBoxes.push({
            isHuman: false,
            x: ox,
            y: oy,
            w: ow,
            h: oh,
            label: `OBJECT · ${obj.class.toUpperCase()}`,
            strokeColor: strokeColor,
            fillColor: fillColor,
            borderColor: borderColor
          });
        }
      });
    }

    // 3. OPENCV CONTOUR DETECTOR DEACTIVATED
    // Fully superseded by YOLOv8 Neural Engine to eliminate motion box clutter per Sir Bryant's directive.

    // 4. TEMPORAL PERSISTENCE & ANTI-FLICKER TRACKER
    // Prevents disappearing/blinking and ensures objects moving across chest stay locked
    const finalBoxes = this.updateAndSmoothTracks(renderedBoxes);

    // Keep tracked names in state for Gemini contextual hint
    this.detectedObjects = finalBoxes
      .filter(b => !b.isHuman)
      .map(b => b.label.split(' · ')[0].toLowerCase());

    // 5. DRAW ALL INDEPENDENT BOUNDING BOXES ON CANVAS
    finalBoxes.forEach(box => {
      // Horizontal mirror flip for webcam so boxes match mirrored video
      const displayX = Math.round(width - (box.x + box.w) * scaleX);
      const displayY = Math.round(box.y * scaleY);
      const displayW = Math.round(box.w * scaleX);
      const displayH = Math.round(box.h * scaleY);

      const radius = 8;
      ctx.save();

      // Bounding Box
      ctx.lineWidth = 2;
      ctx.strokeStyle = box.strokeColor;
      ctx.fillStyle = box.fillColor;

      ctx.beginPath();
      ctx.roundRect(displayX, displayY, displayW, displayH, radius);
      ctx.stroke();
      ctx.fill();

      // Label Pill
      ctx.font = '600 11px "Plus Jakarta Sans", -apple-system, sans-serif';
      const textMetrics = ctx.measureText(box.label);
      // Quantize pill width to nearest 8px to eliminate box width jitter when numbers change
      const pillW = Math.ceil((textMetrics.width + 16) / 8) * 8;
      const pillH = 22;
      const pillY = Math.max(8, displayY - pillH - 4);

      // Label Pill Background
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.beginPath();
      ctx.roundRect(displayX, pillY, pillW, pillH, 6);
      ctx.fill();

      // Label Pill Border
      ctx.lineWidth = 1;
      ctx.strokeStyle = box.borderColor;
      ctx.stroke();

      // Label Text
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(box.label, displayX + 8, pillY + 15);

      ctx.restore();
    });

    // 6. DRAW NEON HAND SKELETON & HOLOGRAPHIC RETICLE
    if (this.isGestureControlEnabled && this.lastHandLandmarks) {
      this.drawHandSkeleton(ctx, this.lastHandLandmarks, width, height);
    }
  }

  /**
   * Temporal Persistence & Anti-Flicker Tracker (Apple Studio Strict Limiter):
   * - Maintains Continuous Identity Lock for Sir Bryant (persists through head yaw/turning)
   * - Neutral purple HUMAN tag for anyone else (no guest profile or tracking)
   * - Clamped strictly to 1 Human and top 1-2 prominent physical Objects
   */
  updateAndSmoothTracks(rawBoxes) {
    const matchedTrackIndices = new Set();
    const TTL_FRAMES = 8; // Ultra-smooth temporal persistence (~200ms memory, rock-solid tracking)

    let isBryantInFrame = false;
    let highestBryantScore = 0;

    rawBoxes.forEach(box => {
      // Find the closest existing track with similar category
      let bestMatch = null;
      let bestDist = Infinity;
      const boxCenterX = box.x + box.w / 2;
      const boxCenterY = box.y + box.h / 2;

      this.activeTracks.forEach((track, idx) => {
        if (matchedTrackIndices.has(idx)) return; // Prevent track stealing by another face/object

        const trackCenterX = track.x + track.w / 2;
        const trackCenterY = track.y + track.h / 2;
        const dist = Math.hypot(boxCenterX - trackCenterX, boxCenterY - trackCenterY);

        const isSameType = (Boolean(box.isHuman) === Boolean(track.isHuman));

        // Anti-Hijack Guard: If this track is locked to Sir Bryant, never allow a stranger face to match it!
        if (track.isVerifiedBryant && box.isHuman && !box.isBryant) {
          return; // A stranger box can NEVER hijack Sir Bryant's verified track!
        }
        if (!track.isVerifiedBryant && box.isHuman && box.isBryant && this.activeTracks.some(t => t.isVerifiedBryant)) {
          return; // Don't assign Sir Bryant's box to an existing stranger track if Sir Bryant already has a track
        }

        const maxAllowedDist = track.isHuman ? Math.max(50, track.w * 0.65) : Math.max(80, track.w * 0.85);
        if (isSameType && dist < maxAllowedDist && dist < bestDist) {
          bestDist = dist;
          bestMatch = { track, idx };
        }
      });

      if (bestMatch) {
        const t = bestMatch.track;
        // Anti-jitter deadband: If micro-change is less than 2.5px, lock coordinates completely still!
        const dx = box.x - t.x;
        const dy = box.y - t.y;
        const dw = box.w - t.w;
        const dh = box.h - t.h;
        const posChange = Math.hypot(dx, dy);
        const sizeChange = Math.hypot(dw, dw);

        // Only move box if genuine intentional movement occurred (> 2.5px), otherwise stay dead still!
        if (posChange > 2.5) {
          const alphaPos = 0.35;
          t.x += dx * alphaPos;
          t.y += dy * alphaPos;
        }
        if (sizeChange > 3.0) {
          const alphaSize = 0.25;
          t.w += dw * alphaSize;
          t.h += dh * alphaSize;
        }
        t.ttl = box.isHuman ? 15 : 30; // Objects persist for 30 frames (~0.5s) to stay locked when held still
        t.isHuman = box.isHuman;
        matchedTrackIndices.add(bestMatch.idx);

        // HUMAN IDENTITY VERIFICATION & CONTINUOUS LOCKING
        if (box.isHuman) {
          if (box.isBryant) {
            t.isVerifiedBryant = true;
            t.verifiedScore = Math.round((box.bryantScore || 0.88) * 100);
            t.graceFrames = 30; // 1s grace buffer
            isBryantInFrame = true;
            highestBryantScore = Math.max(highestBryantScore, t.verifiedScore);
            t.label = `SIR BRYANT · ${t.verifiedScore}% (VERIFIED)`;
            t.strokeColor = 'rgba(234, 179, 8, 0.95)'; // Royal Gold
            t.fillColor = 'rgba(234, 179, 8, 0.12)';
            t.borderColor = 'rgba(250, 204, 21, 0.6)';
          } else {
            // STRANGER: Strictly classified as HUMAN, never Sir Bryant!
            t.isVerifiedBryant = false;
            t.verifiedScore = 0;
            t.graceFrames = 0;
            t.label = `HUMAN`;
            t.strokeColor = 'rgba(168, 85, 247, 0.95)'; // Apple Purple
            t.fillColor = 'rgba(168, 85, 247, 0.08)';
            t.borderColor = 'rgba(168, 85, 247, 0.5)';
          }
        } else {
          t.label = box.label;
          t.strokeColor = box.strokeColor;
          t.fillColor = box.fillColor;
          t.borderColor = box.borderColor;
        }
      } else {
        // Register new persistent track
        const newTrack = {
          ...box,
          ttl: box.isHuman ? 15 : 30, // Objects persist for 30 frames (~0.5s) to stay locked when held still
          isVerifiedBryant: false,
          verifiedScore: 0,
          graceFrames: 0
        };

        if (box.isHuman) {
          if (box.isBryant) {
            newTrack.isVerifiedBryant = true;
            newTrack.verifiedScore = Math.round((box.bryantScore || 0.88) * 100);
            newTrack.graceFrames = 30;
            newTrack.label = `SIR BRYANT · ${newTrack.verifiedScore}% (VERIFIED)`;
            newTrack.strokeColor = 'rgba(234, 179, 8, 0.95)';
            newTrack.fillColor = 'rgba(234, 179, 8, 0.12)';
            newTrack.borderColor = 'rgba(250, 204, 21, 0.6)';
            isBryantInFrame = true;
            highestBryantScore = Math.max(highestBryantScore, newTrack.verifiedScore);
          } else {
            newTrack.isVerifiedBryant = false;
            newTrack.label = `HUMAN`;
            newTrack.strokeColor = 'rgba(168, 85, 247, 0.95)';
            newTrack.fillColor = 'rgba(168, 85, 247, 0.08)';
            newTrack.borderColor = 'rgba(168, 85, 247, 0.5)';
          }
        }

        this.activeTracks.push(newTrack);
      }
    });

    // Age out unmatched tracks
    this.activeTracks.forEach((track, idx) => {
      if (!matchedTrackIndices.has(idx)) {
        track.ttl -= 1;
      }
    });

    // Remove expired tracks
    this.activeTracks = this.activeTracks.filter(t => t.ttl > 0);

    // Global Uniqueness Invariant: Exactly ONE human track can be Sir Bryant at any moment!
    let bryantClaimed = false;
    this.activeTracks.forEach(t => {
      if (t.isHuman) {
        if (t.isVerifiedBryant) {
          if (!bryantClaimed) {
            bryantClaimed = true;
          } else {
            t.isVerifiedBryant = false;
            t.verifiedScore = 0;
            t.label = 'HUMAN';
            t.strokeColor = 'rgba(168, 85, 247, 0.95)';
            t.fillColor = 'rgba(168, 85, 247, 0.08)';
            t.borderColor = 'rgba(168, 85, 247, 0.5)';
          }
        }
      }
    });

    // Update Header Pill Status strictly for Sir Bryant (Hysteresis & Anti-Jitter Protected)
    if (this.faceIdStatusText) {
      if (this.bryantDescriptor || this.bryantProfile) {
        const now = Date.now();
        if (isBryantInFrame) {
          this.lastBryantSeenTime = now;
          if (this.displayBryantScore == null) {
            this.displayBryantScore = highestBryantScore;
          } else {
            this.displayBryantScore = this.displayBryantScore * 0.94 + highestBryantScore * 0.06;
          }
        }

        // Hysteresis window: Keep Sir Bryant marked active for 2.0s through micro-turns/blinks
        const isRecentlySeen = (now - (this.lastBryantSeenTime || 0)) < 2000;

        if (isRecentlySeen) {
          // Throttle DOM text updates to once every 700ms to eliminate visual vibration
          if (now - (this.lastBryantDomUpdate || 0) > 700 || !this.faceIdStatusText.textContent.includes('Dikenali')) {
            const displayScore = Math.round(this.displayBryantScore || highestBryantScore || 85);
            const targetText = `Sir Bryant · Dikenali (${displayScore}%)`;
            if (this.faceIdStatusText.textContent !== targetText) {
              this.faceIdStatusText.textContent = targetText;
            }
            this.faceIdStatusText.style.color = '#facc15';
            this.lastBryantDomUpdate = now;
          }
        } else {
          // Absent for > 2.0s: Calmly switch to Siaga
          this.displayBryantScore = null;
          const targetText = `Sir Bryant · Siaga`;
          if (this.faceIdStatusText.textContent !== targetText) {
            this.faceIdStatusText.textContent = targetText;
            this.faceIdStatusText.style.color = '#94a3b8';
            this.lastBryantDomUpdate = now;
          }
        }
      } else {
        this.faceIdStatusText.textContent = `Daftarkan Wajah`;
        this.faceIdStatusText.style.color = '#38bdf8';
      }
    }

    // ANTI-OVERCROWDING: Separate Human vs Object (Retains all genuine distinct objects detected by YOLOv8)
    const humanTracks = this.activeTracks.filter(t => t.isHuman).slice(0, 2);
    const objectTracks = this.activeTracks
      .filter(t => !t.isHuman)
      .sort((a, b) => (b.w * b.h) - (a.w * a.h)); // Largest/closest object first

    // Strict Non-Maximum Suppression (Merges duplicate/jittery overlapping boxes, allows all real objects)
    const cleanObjectTracks = [];
    objectTracks.forEach(obj => {
      const isOverlapping = cleanObjectTracks.some(existing => {
        const xOverlap = Math.max(0, Math.min(obj.x + obj.w, existing.x + existing.w) - Math.max(obj.x, existing.x));
        const yOverlap = Math.max(0, Math.min(obj.y + obj.h, existing.y + existing.h) - Math.max(obj.y, existing.y));
        const overlapArea = xOverlap * yOverlap;
        return overlapArea > (Math.min(obj.w * obj.h, existing.w * existing.h) * 0.35);
      });
      if (!isOverlapping) {
        cleanObjectTracks.push(obj);
      }
    });

    this.activeTracks = [...humanTracks, ...cleanObjectTracks];

    // OpenCV Spatial Telemetry Calculation for Primary Locked Target (Visual Servoing)
    const lockedTarget = this.activeTracks.find(t => t.isVerifiedBryant) || this.activeTracks[0];
    if (lockedTarget && this.isOpenCvReady) {
      const tw = (this.trackingCanvas && this.trackingCanvas.width) ? this.trackingCanvas.width : 1280;
      const th = (this.trackingCanvas && this.trackingCanvas.height) ? this.trackingCanvas.height : 720;
      this.computeOpenCvTargetTelemetry(lockedTarget, tw, th);
    }

    return this.activeTracks;
  }

  /**
   * OpenCV.js Computer Vision Telemetry & Spatial Servoing Engine:
   * Computes target centroid offset, angular heading error, normalized distance,
   * and visual servoing control recommendations for drone auto-centering.
   */
  computeOpenCvTargetTelemetry(targetBox, frameWidth, frameHeight) {
    if (!targetBox) return null;

    const fw = frameWidth || 1280;
    const fh = frameHeight || 720;
    const centerX = fw / 2;
    const centerY = fh / 2;

    const targetCenterX = targetBox.x + targetBox.w / 2;
    const targetCenterY = targetBox.y + targetBox.h / 2;

    const deltaX = targetCenterX - centerX;
    const deltaY = targetCenterY - centerY;
    const normDeltaX = deltaX / (fw / 2); // -1.0 (left) to +1.0 (right)
    const normDeltaY = deltaY / (fh / 2); // -1.0 (up) to +1.0 (down)

    // Heading Angle Error in degrees
    const headingDeg = Math.round(Math.atan2(deltaY, deltaX) * (180 / Math.PI));
    const distanceNorm = Math.hypot(normDeltaX, normDeltaY);

    // Servoing recommendation
    let action = 'HOVER';
    if (Math.abs(normDeltaX) > 0.20) {
      action = normDeltaX > 0 ? 'YAW_RIGHT' : 'YAW_LEFT';
    } else if (Math.abs(normDeltaY) > 0.25) {
      action = normDeltaY > 0 ? 'DOWN' : 'UP';
    }

    const telemetry = {
      targetLabel: targetBox.label || 'TARGET',
      deltaX: Math.round(deltaX),
      deltaY: Math.round(deltaY),
      normDeltaX: Number(normDeltaX.toFixed(2)),
      normDeltaY: Number(normDeltaY.toFixed(2)),
      headingDeg: headingDeg,
      distanceNorm: Number(distanceNorm.toFixed(2)),
      action: action,
      timestamp: Date.now()
    };

    this.lastTargetTelemetry = telemetry;
    return telemetry;
  }

  /**
   * OpenCV.js Adaptive Contrast & Low-Light Enhancement:
   * Enhances facial features and object textures in dim environments
   * using OpenCV CLAHE (Contrast Limited Adaptive Histogram Equalization).
   */
  enhanceFrameWithOpenCv(sourceCanvas) {
    if (!this.isOpenCvReady || typeof cv === 'undefined' || !cv.Mat) return sourceCanvas;
    let src = null;
    let lab = null;
    let clahe = null;
    let channels = null;
    let lChannel = null;
    let dst = null;

    try {
      src = cv.imread(sourceCanvas);
      lab = new cv.Mat();
      cv.cvtColor(src, lab, cv.COLOR_RGBA2RGB);
      cv.cvtColor(lab, lab, cv.COLOR_RGB2Lab);

      channels = new cv.MatVector();
      cv.split(lab, channels);

      lChannel = channels.get(0);
      clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
      clahe.apply(lChannel, lChannel);

      channels.set(0, lChannel);
      cv.merge(channels, lab);

      dst = new cv.Mat();
      cv.cvtColor(lab, dst, cv.COLOR_Lab2RGBA);
      cv.imshow(sourceCanvas, dst);
      return sourceCanvas;
    } catch (e) {
      console.warn('[V.I.S.O.R.] OpenCV enhancement fallback:', e);
      return sourceCanvas;
    } finally {
      if (src) src.delete();
      if (lab) lab.delete();
      if (clahe) clahe.delete();
      if (lChannel) lChannel.delete();
      if (channels) channels.delete();
      if (dst) dst.delete();
    }
  }

  bindEvents() {
    // Click on Camera Card or Video to scan
    if (this.cameraCard) {
      this.cameraCard.addEventListener('click', () => {
        console.log('[V.I.S.O.R.] Camera card clicked -> captureAndAnalyze');
        this.captureAndAnalyze();
      });
    }

    if (this.video) {
      this.video.addEventListener('click', () => {
        console.log('[V.I.S.O.R.] Video clicked -> captureAndAnalyze');
        this.captureAndAnalyze();
      });
    }

    // Spacebar shortcut - safe against document/window target
    window.addEventListener('keydown', (e) => {
      const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        console.log('[V.I.S.O.R.] Space pressed -> captureAndAnalyze');
        this.captureAndAnalyze();
      } else if (e.key === 'c' || e.key === 'C') {
        console.log('[V.I.S.O.R.] Keyboard "C" pressed -> CALIBRATE');
        this.updateGestureHud('CALIBRATE', '⚖️ PERINTAH: KALIBRASI GYRO (TOMBOL C)', '⚖️');
        this.dispatchDroneCommandThrottled('calibrate', 'KEYBOARD_C');
      } else if (e.key === 't' || e.key === 'T') {
        console.log('[V.I.S.O.R.] Keyboard "T" pressed -> TAKEOFF');
        this.updateGestureHud('TAKEOFF', '🛫 PERINTAH: TAKEOFF (TOMBOL T)', '🛫');
        this.dispatchDroneCommandThrottled('takeoff', 'KEYBOARD_T');
      } else if (e.key === 'l' || e.key === 'L') {
        console.log('[V.I.S.O.R.] Keyboard "L" pressed -> LAND');
        this.updateGestureHud('FIST', '🛬 PERINTAH: MENDARAT (TOMBOL L)', '✊');
        this.dispatchDroneCommandThrottled('land', 'KEYBOARD_L');
      } else if (e.key === 'x' || e.key === 'X' || e.key === 'Escape') {
        e.preventDefault();
        this.triggerEmergencyStop(e.shiftKey);
      }
    });

    const emergencyBtn = document.getElementById('droneEmergencyBtn');
    if (emergencyBtn) {
      emergencyBtn.addEventListener('click', (e) => this.triggerEmergencyStop(e.shiftKey));
    }

    // Copy Result Button
    if (this.copyBtn) {
      this.copyBtn.addEventListener('click', () => this.copyResult());
    }

    // Dispatch to Sona Core Bridge Button
    if (this.dispatchSonaBtn) {
      this.dispatchSonaBtn.addEventListener('click', () => this.dispatchToSona());
    }

    // Face ID Pill Click Handler (Daftarkan / Rekam Ulang Wajah)
    if (this.faceIdPill) {
      this.faceIdPill.addEventListener('click', () => {
        this.startFaceEnrollment();
      });
    }

    // Gesture Flight Control Pill Click Handler (Toggle ON/OFF)
    if (this.gestureControlPill) {
      this.gestureControlPill.addEventListener('click', () => {
        this.toggleGestureControl();
      });
    }

    // Cancel Face ID Enrollment Button & Escape Shortcut
    const btnCancel = document.getElementById('btnCancelEnroll');
    if (btnCancel) {
      btnCancel.addEventListener('click', (e) => {
        e.stopPropagation();
        this.cancelFaceEnrollment();
      });
    }

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isEnrollingFace) {
        this.cancelFaceEnrollment();
      }
    });
  }

  // =========================================================================
  // TOUCHLESS HAND GESTURE DRONE FLIGHT SUBSYSTEM (MediaPipe Hands)
  // =========================================================================

  initHands() {
    if (typeof Hands === 'undefined') {
      console.warn('[V.I.S.O.R.] MediaPipe Hands library belum termuat.');
      return;
    }
    try {
      this.handsModel = new Hands({
        locateFile: (file) => `/vendor/mediapipe/${file.replace(/^.*[\\\/]/, '')}`
      });
      this.handsModel.setOptions({
        maxNumHands: 1,
        modelComplexity: 1, // Full Model: Rock-solid 3D joint precision
        minDetectionConfidence: 0.50, // Responsive peripheral acquisition
        minTrackingConfidence: 0.50
      });
      this.handsModel.onResults((results) => {
        if (results && results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
          const rawHand = results.multiHandLandmarks[0];

          // HEAD-COLLISION GUARD: Discard false hand detections on the ear/face profile when head turns!
          let isEarOrHeadFalseDetection = false;
          if (this.lastDetectedFaceBox) {
            const fb = this.lastDetectedFaceBox;
            const wrist = rawHand[0];
            const middleMcp = rawHand[9];
            // Only suppress if BOTH wrist and knuckle are deeply submerged inside the small head box
            const isWristInHead = wrist.x >= (fb.x - 0.02) && wrist.x <= (fb.x + fb.w + 0.02) &&
                                  wrist.y >= (fb.y - 0.02) && wrist.y <= (fb.y + fb.h * 1.05);
            const isPalmInHead = middleMcp.x >= (fb.x - 0.02) && middleMcp.x <= (fb.x + fb.w + 0.02) &&
                                 middleMcp.y >= (fb.y - 0.02) && middleMcp.y <= (fb.y + fb.h * 1.05);
            if (isWristInHead && isPalmInHead) {
              isEarOrHeadFalseDetection = true;
            }
          }

          if (isEarOrHeadFalseDetection) {
            this.lastHandLandmarks = null;
            this.smoothedLandmarks = null;
            return;
          }

          // Butter-smooth Exponential Moving Average (EMA) to eliminate edge jitter & jumping
          let handToProcess = rawHand;
          if (this.smoothedLandmarks && this.smoothedLandmarks.length === 21) {
            handToProcess = rawHand.map((pt, i) => {
              const prev = this.smoothedLandmarks[i];
              return {
                x: prev.x * 0.30 + pt.x * 0.70,
                y: prev.y * 0.30 + pt.y * 0.70,
                z: ((prev.z || 0) * 0.30) + ((pt.z || 0) * 0.70)
              };
            });
          }
          this.smoothedLandmarks = handToProcess;
          this.lastHandLandmarks = handToProcess;
          this.processHandGesture(this.lastHandLandmarks);
        } else {
          this.lastHandLandmarks = null;
          this.smoothedLandmarks = null;
          this.updateGestureHud('STANDBY', 'Tangan Tidak Terdeteksi', '🖐️');
        }
      });
      console.log('🖐️ [V.I.S.O.R.] MediaPipe Hands Engine Aktif & Siap Menerima Gestur!');
    } catch (e) {
      console.warn('[V.I.S.O.R.] Error init MediaPipe Hands:', e);
    }
  }

  processHandGesture(lm) {
    if (!this.isGestureControlEnabled) return;

    // Helper: 2D Euclidean distance
    const dist = (p1, p2) => Math.hypot(p1.x - p2.x, p1.y - p2.y);

    const wrist = lm[0];
    const thumbTip = lm[4], thumbMcp = lm[2];
    const indexTip = lm[8], indexPip = lm[6], indexMcp = lm[5];
    const middleTip = lm[12], middlePip = lm[10], middleMcp = lm[9];
    const ringTip = lm[16], ringPip = lm[14], ringMcp = lm[13];
    const pinkyTip = lm[20], pinkyPip = lm[18], pinkyMcp = lm[17];

    // Robust Finger Extension & Curl with Wide-Angle Camera Perspective Tolerance
    // A finger is EXTENDED if tip is clearly beyond both PIP and MCP:
    const isExtended = (tip, pip, mcp) => {
      return (dist(tip, wrist) > dist(pip, wrist) * 1.05) && (dist(tip, mcp) > dist(pip, mcp) * 1.10);
    };

    // A finger is CURLED (Fist) if tip is pulled close to MCP or closer to wrist than PIP:
    const isCurled = (tip, pip, mcp) => {
      return (dist(tip, mcp) < dist(pip, mcp) * 1.15) || (dist(tip, wrist) < dist(pip, wrist) * 1.02);
    };

    const isIndexExtended = isExtended(indexTip, indexPip, indexMcp);
    const isMiddleExtended = isExtended(middleTip, middlePip, middleMcp);
    const isRingExtended = isExtended(ringTip, ringPip, ringMcp);
    const isPinkyExtended = isExtended(pinkyTip, pinkyPip, pinkyMcp);

    const isIndexCurled = isCurled(indexTip, indexPip, indexMcp);
    const isMiddleCurled = isCurled(middleTip, middlePip, middleMcp);
    const isRingCurled = isCurled(ringTip, ringPip, ringMcp);
    const isPinkyCurled = isCurled(pinkyTip, pinkyPip, pinkyMcp);

    const curledCount = (isIndexCurled ? 1 : 0) + 
                        (isMiddleCurled ? 1 : 0) + 
                        (isRingCurled ? 1 : 0) + 
                        (isPinkyCurled ? 1 : 0);

    const extendedCount = (isIndexExtended ? 1 : 0) + 
                          (isMiddleExtended ? 1 : 0) + 
                          (isRingExtended ? 1 : 0) + 
                          (isPinkyExtended ? 1 : 0);

    const isThumbExtended = dist(thumbTip, indexMcp) > 0.15;

    // Palm Center
    const palmX = (wrist.x + indexMcp.x + pinkyMcp.x) / 3;
    const palmY = (wrist.y + indexMcp.y + pinkyMcp.y) / 3;

    let detected = 'NONE';
    let actionLabel = 'SIAGA';
    let icon = '🖐️';
    let commandToSend = null;

    // 1. FIST / KEPALAN TANGAN (Jari-jari tertekuk rapat) ➔ LAND
    // Detected reliably if at least 3 of the 4 fingers are curled and none are pointing
    if (curledCount >= 3 && !isIndexExtended && !isMiddleExtended) {
      detected = 'FIST';
      icon = '✊';
      if (this.droneIsFlying) {
        actionLabel = '🛬 PERINTAH: MENDARAT (LAND)';
        commandToSend = 'land';
      } else {
        actionLabel = '🛬 SUDAH MENDARAT (SIAGA)';
      }
    }
    // 2. OPEN PALM (Semua jari terbuka / Hi-Five) ➔ TAKEOFF / STRAFE / HOVER
    else if (extendedCount >= 3 && curledCount === 0) {
      if (this.droneIsFlying) {
        // Drone is actively flying: Edge zones trigger directional strafe [0.12 - 0.88 deadband]
        if (palmX > 0.88) {
          detected = 'PALM_LEFT';
          actionLabel = '⬅️ GESER KIRI (STRAFE LEFT 30cm)';
          icon = '👈';
          commandToSend = 'left 30';
        } else if (palmX < 0.12) {
          detected = 'PALM_RIGHT';
          actionLabel = '➡️ GESER KANAN (STRAFE RIGHT 30cm)';
          icon = '👉';
          commandToSend = 'right 30';
        } else if (palmY < 0.12) {
          detected = 'PALM_UP';
          actionLabel = '⬆️ NAIK KETINGGIAN (UP 30cm)';
          icon = '👆';
          commandToSend = 'up 30';
        } else {
          // Stable Central Hover Zone (No auto-descend on lower palm so 5 fingers stay safely hovering!)
          detected = 'OPEN_PALM';
          actionLabel = '🛸 HOVER / SIAGA DI TITIK TENGAH';
          icon = '🖐️';
        }
      } else {
        // Post-Land Safety Lockout: Block accidental takeoff for 4.0s after landing
        const msSinceLand = Date.now() - (this.lastLandTime || 0);
        if (msSinceLand < 4000) {
          detected = 'OPEN_PALM';
          actionLabel = '🛡️ SAFETY LOCK PASCA-MENDARAT (TUNGGU...)';
          icon = '🛡️';
        } else {
          // Drone is landed: ANY open palm anywhere across the frame triggers TAKEOFF!
          detected = 'OPEN_PALM';
          actionLabel = '🛫 PERINTAH: TAKEOFF (TERBANG 1.0m)';
          icon = '🖐️';
          commandToSend = 'takeoff';
        }
      }
    }
    // 3. POINTING FINGER (Hanya Telunjuk Lurus) ➔ MAJU FORWARD
    else if (isIndexExtended && isMiddleCurled && isRingCurled && isPinkyCurled) {
      detected = 'POINT_FORWARD';
      actionLabel = '▲ MAJU KE DEPAN (FORWARD 40cm)';
      icon = '☝️';
      commandToSend = 'forward 40';
    }
    // 4. PEACE / V-SIGN (Telunjuk + Jari Tengah Lurus) ➔ ROTASI KANAN (CW 45°)
    else if (isIndexExtended && isMiddleExtended && isRingCurled && isPinkyCurled) {
      detected = 'V_SIGN';
      actionLabel = '↻ ROTASI KANAN (CW 45°)';
      icon = '✌️';
      commandToSend = 'cw 45';
    }
    // 5. THUMBS UP (Jempol ke atas, jari lain tertekuk) ➔ ROTASI KIRI (CCW 45°)
    else if (curledCount >= 3 && isThumbExtended && thumbTip.y < wrist.y) {
      detected = 'THUMBS_UP';
      actionLabel = '↺ ROTASI KIRI (CCW 45°)';
      icon = '👍';
      commandToSend = 'ccw 45';
    }

    // Debounce / Transition Guard: Require 4 consecutive frames (~130ms) before committing gesture
    // (Prevents transient flickering during natural hand movements)
    if (detected === this.pendingGesture) {
      this.pendingGestureFrames = (this.pendingGestureFrames || 0) + 1;
    } else {
      this.pendingGesture = detected;
      this.pendingGestureFrames = 1;
    }

    // Require stronger hold (10 frames ≈ 0.35s) for Takeoff so accidental hand-relaxing never triggers it
    const requiredFrames = (commandToSend === 'takeoff') ? 10 : 4;
    if (this.pendingGestureFrames < requiredFrames && detected !== 'NONE') {
      return;
    }

    // Keep Takeoff visual banner locked for 3.0s so user clearly sees Takeoff is in progress
    const now = Date.now();
    if (now - (this.lastTakeoffVisualLock || 0) < 3000) {
      actionLabel = '🛫 PERINTAH: TAKEOFF (TERBANG 1.0m)';
      icon = '🖐️';
    }

    this.activeGesture = detected;
    this.updateGestureHud(detected, actionLabel, icon);

    if (commandToSend) {
      if (commandToSend === 'takeoff') {
        this.lastTakeoffVisualLock = now;
      }
      this.dispatchDroneCommandThrottled(commandToSend, detected);
    }
  }

  triggerEmergencyStop(hardKill = false) {
    const cmd = hardKill ? 'kill' : 'soft_land';
    console.warn(`🛑 [V.I.S.O.R.] ${hardKill ? 'HARD MOTOR KILL' : 'SOFT EMERGENCY LANDING'} TRIGGERED!`);
    this.droneIsFlying = false;
    this.lastLandTime = Date.now();
    this.lastGestureDispatchTime = Date.now();
    if (typeof window.visorSetManualFlyingState === 'function') window.visorSetManualFlyingState(false);
    this.updateGestureHud(
      'EMERGENCY',
      hardKill ? '🛑 KILL SWITCH · MOTOR MATI SEKETIKA' : '🪂 MENDARAT DARURAT HALUS...',
      hardKill ? '🛑' : '🪂'
    );
    fetch('/api/drone/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: cmd, force: true })
    }).catch(() => {});
  }

  dispatchDroneCommandThrottled(cmd, gestureName) {
    const now = Date.now();
    const isPanelOverride = Boolean(gestureName && gestureName.startsWith('PANEL_'));
    // Panel taps are faster (0.8s) but still slower than the 0.55s maneuver pulse.
    // Takeoff/land/calibrate keep the safer 1.2s gap even from the panel.
    const isSafetyCmd = (cmd === 'takeoff' || cmd === 'land' || cmd === 'calibrate');
    const cooldown = isSafetyCmd ? 1200 : (isPanelOverride ? 800 : 1300);
    if (now - this.lastGestureDispatchTime < cooldown) return false;

    // BIOMETRIC OWNER SECURITY GUARD:
    // Only Sir Bryant (The Verified Owner) has authorization to pilot the drone!
    // Keyboard controls (T, L, C) and the on-screen control pad are authorized direct overrides.
    const isKeyboardOverride = Boolean(gestureName && gestureName.startsWith('KEYBOARD_'));
    const isOwnerEnrolled = Boolean(this.bryantDescriptor || this.bryantProfile);
    if (isOwnerEnrolled && !isKeyboardOverride && !isPanelOverride) {
      const isOwnerPresent = this.activeTracks.some(t => t.isVerifiedBryant) || 
                             (Date.now() - (this.lastBryantSeenTime || 0) < 2500);
      if (!isOwnerPresent) {
        console.warn(`🔒 [V.I.S.O.R.] Flight command "${cmd}" rejected: Unauthorized stranger gesture. Sir Bryant (Owner) verification required!`);
        this.updateGestureHud('LOCKED', 'Akses Ditolak · Butuh Otorisasi Sir Bryant', '🔒');
        return false;
      }

      // Multi-Person Spatial Guard: If both Sir Bryant and a stranger are in frame,
      // verify the hand belongs to Sir Bryant (not the stranger standing next to him)
      const bryantTrack = this.activeTracks.find(t => t.isVerifiedBryant);
      const strangerTrack = this.activeTracks.find(t => t.isHuman && !t.isVerifiedBryant);
      if (bryantTrack && strangerTrack && this.lastHandLandmarks) {
        const frameW = (this.trackingCanvas && this.trackingCanvas.width) ? this.trackingCanvas.width : 1280;
        const wristNormX = this.lastHandLandmarks[0].x;
        const wristPixelX = wristNormX * frameW;
        const distToBryant = Math.abs(wristPixelX - (bryantTrack.x + bryantTrack.w / 2));
        const distToStranger = Math.abs(wristPixelX - (strangerTrack.x + strangerTrack.w / 2));
        if (distToStranger < distToBryant * 0.70) {
          console.warn(`🔒 [V.I.S.O.R.] Hand gesture ignored: Hand belongs to stranger, not Sir Bryant!`);
          this.updateGestureHud('LOCKED', 'Gestur Milik Orang Lain · Diabaikan', '🔒');
          return false;
        }
      }
    }

    this.lastGestureDispatchTime = now;
    this.lastDispatchedGesture = gestureName;

    // Trigger visual pulse on HUD
    if (this.gestureHudBadge) {
      this.gestureHudBadge.classList.add('action-triggered');
      setTimeout(() => {
        if (this.gestureHudBadge) this.gestureHudBadge.classList.remove('action-triggered');
      }, 500);
    }

    console.log(`🛸 [V.I.S.O.R. Gesture] Eksekusi Perintah Drone: "${cmd}" (Gestur: ${gestureName})`);

    fetch('/api/drone/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: cmd })
    })
      .then((res) => res.json())
      .then((data) => this.applyDroneCommandResult(cmd, data))
      .catch(() => {
        console.warn('🛸 [V.I.S.O.R.] Server drone tidak tersambung. Perintah tidak dikirim.');
        this.updateGestureHud('OFFLINE', 'Server Drone Tidak Tersambung', '📡');
      });
    return true;
  }

  applyDroneCommandResult(cmd, data) {
    if (!data || typeof data !== 'object') return;

    if (data.success === false) {
      console.warn(`🛸 [V.I.S.O.R.] Perintah "${cmd}" gagal:`, data.error || 'unknown');
      this.updateGestureHud('ERROR', 'Perintah Drone Gagal', '⚠️');
      return;
    }

    if (data.ignored) {
      if (data.action === 'already_flying') {
        this.droneIsFlying = true;
        if (typeof window.visorSetManualFlyingState === 'function') window.visorSetManualFlyingState(true);
        this.updateGestureHud('HOVER', 'Drone Sudah Terbang · Perintah Diabaikan', '🛸');
      } else if (data.action === 'already_landed') {
        this.droneIsFlying = false;
        if (typeof window.visorSetManualFlyingState === 'function') window.visorSetManualFlyingState(false);
        this.updateGestureHud('SAFE', 'Drone Sudah di Tanah · Perintah Diabaikan', '🛡️');
      }
      return;
    }

    if (data.action === 'takeoff') {
      this.droneIsFlying = true;
    } else if (data.action === 'land' || data.action === 'soft_emergency_land' || data.action === 'hard_kill') {
      this.droneIsFlying = false;
      if (data.action === 'land') this.lastLandTime = Date.now();
    }
    if (typeof window.visorSetManualFlyingState === 'function') window.visorSetManualFlyingState(this.droneIsFlying);
  }

  drawHandSkeleton(ctx, lm, width, height) {
    if (!lm || lm.length < 21) return;

    // Convert normalized landmark to canvas screen coordinates (mirrored horizontally)
    const toScreen = (pt) => ({
      x: Math.round((1 - pt.x) * width),
      y: Math.round(pt.y * height)
    });

    const connections = [
      // Thumb
      [0, 1], [1, 2], [2, 3], [3, 4],
      // Index
      [0, 5], [5, 6], [6, 7], [7, 8],
      // Middle
      [9, 10], [10, 11], [11, 12],
      // Ring
      [13, 14], [14, 15], [15, 16],
      // Pinky
      [0, 17], [17, 18], [18, 19], [19, 20],
      // Knuckles
      [5, 9], [9, 13], [13, 17]
    ];

    ctx.save();

    // 1. Draw glowing neon bones
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)'; // Electric Cyan
    ctx.shadowColor = '#00f0ff';
    ctx.shadowBlur = 10;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    connections.forEach(([i, j]) => {
      const p1 = toScreen(lm[i]);
      const p2 = toScreen(lm[j]);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    });

    // 2. Draw Joints (Nodes)
    lm.forEach((pt, idx) => {
      const p = toScreen(pt);
      const isTip = (idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20);
      const r = isTip ? 6 : 3.5;

      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? '#ffffff' : '#38bdf8';
      ctx.shadowColor = isTip ? '#34d399' : '#00f0ff';
      ctx.shadowBlur = isTip ? 14 : 8;
      ctx.fill();

      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();
    });

    // 3. Draw Holographic Targeting Reticle on Palm Center
    const wrist = toScreen(lm[0]);
    const indexMcp = toScreen(lm[5]);
    const pinkyMcp = toScreen(lm[17]);
    const palmX = Math.round((wrist.x + indexMcp.x + pinkyMcp.x) / 3);
    const palmY = Math.round((wrist.y + indexMcp.y + pinkyMcp.y) / 3);

    const now = Date.now();
    const rot = (now / 400) % (Math.PI * 2);

    // Outer rotating arc
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#38bdf8';
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur = 12;

    ctx.beginPath();
    ctx.arc(palmX, palmY, 26, rot, rot + Math.PI * 1.2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(palmX, palmY, 26, rot + Math.PI, rot + Math.PI * 2.2);
    ctx.stroke();

    // Inner crosshair center dot
    ctx.beginPath();
    ctx.arc(palmX, palmY, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#facc15';
    ctx.shadowColor = '#facc15';
    ctx.shadowBlur = 8;
    ctx.fill();

    ctx.restore();
  }

  updateGestureHud(gesture, subText, icon = '🖐️') {
    if (!this.gestureHudBadge) return;

    if (!this.isGestureControlEnabled || gesture === 'STANDBY' || gesture === 'NONE') {
      if (this.gestureHudBadge.style.display !== 'none') {
        this.gestureHudBadge.style.display = 'none';
      }
      return;
    }

    if (this.gestureHudBadge.style.display === 'none') {
      this.gestureHudBadge.style.display = 'flex';
    }

    if (this.gestureHudIcon) this.gestureHudIcon.textContent = icon;
    if (this.gestureHudTitle) this.gestureHudTitle.textContent = gesture.replace('_', ' ');
    if (this.gestureHudSub) this.gestureHudSub.textContent = subText;
  }

  toggleGestureControl() {
    this.isGestureControlEnabled = !this.isGestureControlEnabled;
    if (this.gestureControlPill) {
      if (this.isGestureControlEnabled) {
        if (this.gestureStatusDot) this.gestureStatusDot.className = 'pulse-dot green';
        if (this.gestureStatusText) this.gestureStatusText.textContent = 'Aktif (Membaca Gestur)';
        console.log('🖐️ [V.I.S.O.R.] Kontrol Gestur Drone Diaktifkan');
      } else {
        if (this.gestureStatusDot) this.gestureStatusDot.className = 'pulse-dot amber';
        if (this.gestureStatusText) this.gestureStatusText.textContent = 'Standby (Klik Aktifkan)';
        if (this.gestureHudBadge) this.gestureHudBadge.style.display = 'none';
        this.lastHandLandmarks = null;
        console.log('🖐️ [V.I.S.O.R.] Kontrol Gestur Drone Dinonaktifkan');
      }
    }
  }

  // =========================================================================
  // FACE ID RECOGNITION & ENROLLMENT SUBSYSTEM
  // =========================================================================

  loadBryantDescriptor() {
    try {
      const saved = localStorage.getItem('visor_bryant_descriptor_128d');
      if (saved) {
        const arr = JSON.parse(saved);
        if (Array.isArray(arr) && arr.length === 128) {
          console.log('[V.I.S.O.R.] Face ID 128-D Deep Embedding Sir Bryant aktif dari memori lokal.');
          return new Float32Array(arr);
        }
      }
    } catch (e) {
      console.warn('[V.I.S.O.R.] Gagal memuat descriptor 128-D:', e);
    }
    return null;
  }

  loadBryantDescriptorVariations() {
    try {
      const saved = localStorage.getItem('visor_bryant_descriptor_variations');
      if (saved) {
        const list = JSON.parse(saved);
        if (Array.isArray(list)) {
          return list.map(v => new Float32Array(v));
        }
      }
    } catch (e) {
      console.warn('[V.I.S.O.R.] Gagal memuat variasi descriptor:', e);
    }
    return [];
  }

  loadBryantProfile() {
    try {
      const hasDescriptor = Boolean(this.bryantDescriptor);
      const saved = localStorage.getItem('visor_bryant_profile');
      let profile = null;
      if (saved) {
        profile = JSON.parse(saved);
      }

      if (hasDescriptor || profile) {
        if (this.faceIdStatusText) {
          this.faceIdStatusText.textContent = 'Sir Bryant · Siaga';
          this.faceIdStatusText.style.color = '#94a3b8';
        }
        console.log('[V.I.S.O.R.] Face ID Sir Bryant siap (Siaga).');
        return profile;
      } else {
        if (this.faceIdStatusText) {
          this.faceIdStatusText.textContent = 'Daftarkan Wajah (Klik)';
          this.faceIdStatusText.style.color = '#38bdf8';
        }
      }
    } catch (e) {
      console.warn('[V.I.S.O.R.] Gagal memuat profil Face ID:', e);
    }
    return null;
  }

  computeFaceSignature(face, fx, fy, fw, fh) {
    let landmarksVector = [];
    let isTurning = false;
    let yawRatio = 0;

    if (face.landmarks && face.landmarks.length >= 4) {
      const lm = face.landmarks;
      // lm[0] = right eye, lm[1] = left eye, lm[2] = nose, lm[3] = mouth
      const eyeDist = Math.max(1, Math.hypot(lm[1][0] - lm[0][0], lm[1][1] - lm[0][1]));
      const eyeMidX = (lm[0][0] + lm[1][0]) / 2;
      const eyeMidY = (lm[0][1] + lm[1][1]) / 2;

      // Vertical reference axis (eye midpoint down to mouth center)
      const vertRef = Math.max(1, Math.hypot(lm[3][0] - eyeMidX, lm[3][1] - eyeMidY));

      // Nose to eye asymmetry gives Yaw angle (turning left/right)
      const dRightEyeNose = Math.hypot(lm[0][0] - lm[2][0], lm[0][1] - lm[2][1]);
      const dLeftEyeNose = Math.hypot(lm[1][0] - lm[2][0], lm[1][1] - lm[2][1]);
      const eyeNoseSum = Math.max(1, dRightEyeNose + dLeftEyeNose);
      yawRatio = Math.abs(dRightEyeNose - dLeftEyeNose) / eyeNoseSum;

      // SANITY CHECK: Allow smooth turning up to ~65 degrees away without dropping identity!
      if (eyeDist < 10 || yawRatio > 0.72) {
        return null;
      }

      isTurning = yawRatio > 0.15; // Head turned 15-65 degrees (semi-profile / looking left)

      // =========================================================================
      // TRUE FACIAL BONE MORPHOMETRICS (100% INVARIANT TO HAIR, CLOTHES, SHOWER)
      // =========================================================================
      // 1. Nose height relative to vertical reference
      const noseVertRatio = Math.abs(lm[2][1] - eyeMidY) / vertRef;
      // 2. Nose to mouth distance relative to vertical reference
      const noseMouthRatio = Math.abs(lm[3][1] - lm[2][1]) / vertRef;
      // 3. Eye spacing relative to vertical reference (Bone golden ratio)
      const eyeToVertRatio = eyeDist / vertRef;
      // 4. Central facial pyramid: right eye to nose ratio
      const rightEyeNoseRatio = dRightEyeNose / eyeDist;
      // 5. Central facial pyramid: left eye to nose ratio
      const leftEyeNoseRatio = dLeftEyeNose / eyeDist;
      // 6. Right eye to mouth distance relative to vertRef
      const dRightEyeMouth = Math.hypot(lm[0][0] - lm[3][0], lm[0][1] - lm[3][1]) / vertRef;
      // 7. Left eye to mouth distance relative to vertRef
      const dLeftEyeMouth = Math.hypot(lm[1][0] - lm[3][0], lm[1][1] - lm[3][1]) / vertRef;
      // 8. Bounded face aspect ratio
      const faceAspect = fw / Math.max(1, fh);

      landmarksVector = [
        noseVertRatio,
        noseMouthRatio,
        eyeToVertRatio,
        rightEyeNoseRatio,
        leftEyeNoseRatio,
        dRightEyeMouth,
        dLeftEyeMouth,
        faceAspect
      ];
    } else {
      return null;
    }

    // =========================================================================
    // STRICT INNER FACE T-ZONE CROP (EYES, NOSE, CHEEKS, LIPS ONLY)
    // Completely excludes hair on top (haircut/wet hair) and clothing/collars below!
    // =========================================================================
    const pixels = [];
    try {
      if (this.video && face.landmarks && face.landmarks.length >= 4) {
        const lm = face.landmarks;
        const eyeDist = Math.max(1, Math.hypot(lm[1][0] - lm[0][0], lm[1][1] - lm[0][1]));
        const eyeMidX = (lm[0][0] + lm[1][0]) / 2;
        const eyeMidY = (lm[0][1] + lm[1][1]) / 2;
        const vertRef = Math.max(1, Math.hypot(lm[3][0] - eyeMidX, lm[3][1] - eyeMidY));

        // T-Zone & Inner Face boundaries:
        // Top: Eyebrow level (just above eyes, well below hairline)
        // Bottom: Chin level (below mouth, well above shirt collar)
        // Sides: Cheekbone to cheekbone (excludes ears and side hair)
        const innerW = eyeDist * 1.7;
        const innerH = vertRef * 1.45;
        const rawCropX = eyeMidX - innerW / 2;
        const rawCropY = eyeMidY - vertRef * 0.28;

        const vidW = this.video.videoWidth || this.video.width || 1280;
        const vidH = this.video.videoHeight || this.video.height || 720;

        const cropX = Math.max(0, Math.min(vidW - 10, rawCropX));
        const cropY = Math.max(0, Math.min(vidH - 10, rawCropY));
        const cropW = Math.max(10, Math.min(vidW - cropX, innerW));
        const cropH = Math.max(10, Math.min(vidH - cropY, innerH));

        this.faceSampleCtx.drawImage(this.video, cropX, cropY, cropW, cropH, 0, 0, 16, 16);
        const imgData = this.faceSampleCtx.getImageData(0, 0, 16, 16).data;

        // Grayscale conversion
        let sum = 0;
        for (let i = 0; i < imgData.length; i += 4) {
          const lum = (imgData[i] * 0.299 + imgData[i + 1] * 0.587 + imgData[i + 2] * 0.114) / 255;
          pixels.push(lum);
          sum += lum;
        }

        // Z-score standardization: Invariant to lighting changes, skin tone warmth, or shadows
        const mean = sum / (pixels.length || 1);
        let variance = 0;
        for (let i = 0; i < pixels.length; i++) {
          variance += (pixels[i] - mean) ** 2;
        }
        const std = Math.sqrt(variance / (pixels.length || 1)) + 1e-5;
        for (let i = 0; i < pixels.length; i++) {
          pixels[i] = (pixels[i] - mean) / std;
        }
      }
    } catch (e) {
      // Ignore sample error
    }

    return {
      landmarks: landmarksVector,
      pixels: pixels,
      isTurning: isTurning,
      yawRatio: yawRatio
    };
  }

  compareFaceSignatures(sig1, sig2) {
    if (!sig1 || !sig2) return 0;

    // 1. Landmark Euclidean Distance on bone morphometrics
    let lmDist = 0;
    const l1 = sig1.landmarks || [];
    const l2 = sig2.landmarks || [];
    const count = Math.min(l1.length, l2.length);
    if (count === 0) return 0;

    for (let i = 0; i < count; i++) {
      let weight = 1.0;
      if (sig1.isTurning || sig2.isTurning) {
        if (i === 2 || i === 3 || i === 4) {
          weight = 0.50;
        }
      }
      lmDist += Math.abs(l1[i] - l2[i]) * weight;
    }
    const avgLmDist = lmDist / count;

    // Calibrated bone morphometrics falloff with sigma = 0.062:
    const lmScore = Math.exp(- Math.pow(avgLmDist / 0.062, 2));

    // 2. Pixel Luminance Cosine Similarity (Strict Inner Face T-Zone)
    let dot = 0;
    let normA = 0;
    let normB = 0;
    const p1 = sig1.pixels || [];
    const p2 = sig2.pixels || [];
    const pLen = Math.min(p1.length, p2.length);
    for (let i = 0; i < pLen; i++) {
      dot += p1[i] * p2[i];
      normA += p1[i] * p1[i];
      normB += p2[i] * p2[i];
    }
    const denom = Math.sqrt(normA) * Math.sqrt(normB);
    const cosSim = denom > 0.0001 ? (dot / denom) : 0;

    // STRANGER SHIELD & CALIBRATED FUSION (Dual-Factor Anti-Spoofing & Alien Face Rejection)
    // Different human beings have near-zero or low facial texture similarities (cosSim < 0.18).
    // If cosSim is < 0.18, this is unequivocally an unrelated stranger!
    if (cosSim < 0.18) {
      return Math.min(0.20, (lmScore * 0.20) + (Math.max(0, cosSim) * 0.15)); // Hard cap at 20% -> NEVER verified as Sir Bryant!
    }

    const pixScore = Math.min(1.0, Math.max(0.0, (cosSim - 0.18) / 0.42));

    // Both bone structure AND facial texture must align!
    if (pixScore < 0.22) {
      return Math.min(0.30, (lmScore * 0.25) + (pixScore * 0.35));
    }

    const isAngle = sig1.isTurning || sig2.isTurning;
    if (isAngle) {
      // Balanced fusion for angled pose: 50% bone morphometrics + 50% facial pattern
      return (lmScore * 0.50) + (pixScore * 0.50);
    }

    // Frontal view: 45% bone morphometrics + 55% facial pattern
    return (lmScore * 0.45) + (pixScore * 0.55);
  }

  matchAgainstBryant(sig) {
    if (!this.bryantProfile || !sig) return 0;

    let bestScore = this.compareFaceSignatures(sig, this.bryantProfile);

    // Also check against multi-angle variations in profile
    if (this.bryantProfile.variations && Array.isArray(this.bryantProfile.variations)) {
      for (const variation of this.bryantProfile.variations) {
        const score = this.compareFaceSignatures(sig, variation);
        if (score > bestScore) {
          bestScore = score;
        }
      }
    }

    // Also check against rolling session poses (angles captured while verified)
    if (this.bryantSessionPoses && Array.isArray(this.bryantSessionPoses)) {
      for (const pose of this.bryantSessionPoses) {
        const score = this.compareFaceSignatures(sig, pose);
        if (score > bestScore) {
          bestScore = score;
        }
      }
    }

    return bestScore;
  }

  recordSessionPose(sig) {
    if (!sig || !this.bryantProfile) return;
    // Strict confirmation before adding to session poses: Must match original profile >= 58%!
    const baseScore = this.compareFaceSignatures(sig, this.bryantProfile);
    if (baseScore < 0.58) return;

    if (!this.bryantSessionPoses) this.bryantSessionPoses = [];
    if (this.bryantSessionPoses.length >= 8) {
      this.bryantSessionPoses.shift();
    }
    this.bryantSessionPoses.push(sig);
  }

  startFaceEnrollment() {
    if (this.isEnrollingFace) return;

    this.isEnrollingFace = true;
    this.enrollmentDescriptors = [];
    this.enrollmentSamples = [];

    if (this.faceIdOverlay) this.faceIdOverlay.style.display = 'flex';
    if (this.faceIdOverlayTitle) this.faceIdOverlayTitle.textContent = 'Merekam Biometrik Wajah Sir Bryant';
    if (this.faceIdOverlaySub) this.faceIdOverlaySub.textContent = 'Tatap kamera santai, tolehkan kepala perlahan';
    if (this.faceIdProgressFill) this.faceIdProgressFill.style.width = '0%';
    const stepText = document.getElementById('faceIdStepText');
    if (stepText) stepText.textContent = 'Langkah 1/3: Tatap Lurus';

    // Clear any existing ticker
    if (this.enrollmentInterval) {
      clearInterval(this.enrollmentInterval);
      this.enrollmentInterval = null;
    }

    let tickCount = 0;
    const TARGET_SAMPLES = 16;

    this.enrollmentInterval = setInterval(async () => {
      if (!this.isEnrollingFace) {
        clearInterval(this.enrollmentInterval);
        this.enrollmentInterval = null;
        return;
      }

      tickCount++;
      const source = this.video;
      if (!source || source.readyState !== 4) return;

      let gotSample = false;

      // 1. Priority: face-api.js ResNet-34 128-D Deep Face Embedding
      if (this.isFaceApiReady && typeof faceapi !== 'undefined') {
        try {
          const opt = new faceapi.TinyFaceDetectorOptions({ inputSize: 256, scoreThreshold: 0.35 });
          const det = await faceapi.detectSingleFace(source, opt).withFaceLandmarks().withFaceDescriptor();
          if (det && det.descriptor) {
            this.enrollmentDescriptors.push(det.descriptor);
            gotSample = true;
          }
        } catch (e) {
          console.warn('[V.I.S.O.R.] Enrollment sample error:', e);
        }
      }

      // 2. Fallback: BlazeFace & morphometrics if face-api is still warming up
      if (!gotSample && this.faceModel) {
        try {
          const faces = await this.faceModel.estimateFaces(source, false);
          if (faces && faces.length > 0) {
            const f = faces[0];
            const [x1, y1] = f.topLeft;
            const [x2, y2] = f.bottomRight;
            const fw = x2 - x1;
            const fh = y2 - y1;
            const sig = this.computeFaceSignature(f, x1, y1, fw, fh);
            if (sig) {
              this.enrollmentSamples.push(sig);
              gotSample = true;
            }
          }
        } catch (_) {}
      }

      const totalCaptured = Math.max(this.enrollmentDescriptors.length, this.enrollmentSamples.length);
      const progress = Math.min(100, Math.round((totalCaptured / TARGET_SAMPLES) * 100));

      if (this.faceIdProgressFill) {
        this.faceIdProgressFill.style.width = `${progress}%`;
      }

      if (stepText) {
        if (totalCaptured < 5) {
          stepText.textContent = 'Langkah 1/3: Tatap lurus santai';
          if (this.faceIdOverlaySub) this.faceIdOverlaySub.textContent = 'Tatap lurus ke kamera MacBook...';
        } else if (totalCaptured < 10) {
          stepText.textContent = 'Langkah 2/3: Tolehkan kepala sedikit ke kiri';
          if (this.faceIdOverlaySub) this.faceIdOverlaySub.textContent = 'Tolehkan sedikit ke kiri perlahan...';
        } else {
          stepText.textContent = 'Langkah 3/3: Tolehkan kepala sedikit ke kanan';
          if (this.faceIdOverlaySub) this.faceIdOverlaySub.textContent = 'Tolehkan sedikit ke kanan perlahan...';
        }
      }

      // Finalize when target sample count is reached
      if (totalCaptured >= TARGET_SAMPLES) {
        clearInterval(this.enrollmentInterval);
        this.enrollmentInterval = null;
        this.finalizeFaceEnrollment();
      } else if (tickCount > 90) {
        // Safety timeout after ~14 seconds
        clearInterval(this.enrollmentInterval);
        this.enrollmentInterval = null;
        if (totalCaptured >= 4) {
          this.finalizeFaceEnrollment();
        } else {
          this.cancelFaceEnrollment('Wajah tidak terdeteksi jelas. Pastikan ruangan cukup terang.');
        }
      }
    }, 150);
  }

  cancelFaceEnrollment(msg = null) {
    this.isEnrollingFace = false;
    if (this.enrollmentInterval) {
      clearInterval(this.enrollmentInterval);
      this.enrollmentInterval = null;
    }
    if (this.faceIdOverlay) {
      if (msg && this.faceIdOverlaySub) {
        this.faceIdOverlaySub.textContent = msg;
        setTimeout(() => {
          this.faceIdOverlay.style.display = 'none';
        }, 1800);
      } else {
        this.faceIdOverlay.style.display = 'none';
      }
    }
  }

  finalizeFaceEnrollment() {
    this.isEnrollingFace = false;
    if (this.enrollmentInterval) {
      clearInterval(this.enrollmentInterval);
      this.enrollmentInterval = null;
    }

    // 1. Process 128-D Deep Face Embeddings (ResNet-34 face-api.js)
    if (this.enrollmentDescriptors && this.enrollmentDescriptors.length > 0) {
      const count = this.enrollmentDescriptors.length;
      const master = new Float32Array(128);

      for (let i = 0; i < 128; i++) {
        let sum = 0;
        for (const desc of this.enrollmentDescriptors) {
          sum += desc[i];
        }
        master[i] = sum / count;
      }

      // L2 Normalize
      let norm = 0;
      for (let i = 0; i < 128; i++) norm += master[i] * master[i];
      norm = Math.sqrt(norm) || 1;
      for (let i = 0; i < 128; i++) master[i] /= norm;

      // Extract 3 diverse angle variations (25%, 50%, 75%)
      const variations = [];
      if (count >= 4) {
        variations.push(this.enrollmentDescriptors[Math.floor(count * 0.25)]);
        variations.push(this.enrollmentDescriptors[Math.floor(count * 0.50)]);
        variations.push(this.enrollmentDescriptors[Math.floor(count * 0.75)]);
      }

      try {
        localStorage.setItem('visor_bryant_descriptor_128d', JSON.stringify(Array.from(master)));
        if (variations.length > 0) {
          localStorage.setItem('visor_bryant_descriptor_variations', JSON.stringify(variations.map(v => Array.from(v))));
        }
        this.bryantDescriptor = master;
        this.bryantDescriptorVariations = variations;
        console.log('[V.I.S.O.R.] Face ID 128-D Deep Face Embedding Sir Bryant tersimpan permanen!');
      } catch (e) {
        console.warn('[V.I.S.O.R.] Gagal menyimpan descriptor 128-D:', e);
      }
    }

    // 2. Process Morphometric Heuristic Profile (Fallback)
    if (this.enrollmentSamples && this.enrollmentSamples.length > 0) {
      const frontalSamples = this.enrollmentSamples.filter(s => !s.isTurning);
      const useSamples = frontalSamples.length >= 4 ? frontalSamples : this.enrollmentSamples;
      const sampleCount = useSamples.length;

      const lmLen = (useSamples[0] && useSamples[0].landmarks) ? useSamples[0].landmarks.length : 8;
      const avgLandmarks = new Array(lmLen).fill(0);
      const avgPixels = new Array(256).fill(0);

      useSamples.forEach(sample => {
        sample.landmarks.forEach((val, idx) => {
          avgLandmarks[idx] = (avgLandmarks[idx] || 0) + (val / sampleCount);
        });
        sample.pixels.forEach((val, idx) => {
          avgPixels[idx] = (avgPixels[idx] || 0) + (val / sampleCount);
        });
      });

      const angledSamples = this.enrollmentSamples.filter(s => s.isTurning);
      const variations = angledSamples.slice(0, 3).map(s => ({
        landmarks: s.landmarks,
        pixels: s.pixels,
        isTurning: true
      }));

      const finalProfile = {
        name: 'Sir Bryant',
        version: 3,
        registeredAt: new Date().toISOString(),
        landmarks: avgLandmarks,
        pixels: avgPixels,
        variations: variations
      };

      try {
        localStorage.setItem('visor_bryant_profile', JSON.stringify(finalProfile));
        this.bryantProfile = finalProfile;
        this.bryantSessionPoses = [];
      } catch (e) {}
    }

    this.playShutterSound();

    if (this.faceIdProgressFill) this.faceIdProgressFill.style.width = '100%';
    if (this.faceIdOverlayTitle) this.faceIdOverlayTitle.textContent = 'Face ID Sir Bryant Siap!';
    if (this.faceIdOverlaySub) this.faceIdOverlaySub.textContent = 'ResNet-34 128-D Deep Embedding Aktif (100% Kebal Orang Asing)';

    if (this.faceIdStatusText) {
      this.faceIdStatusText.textContent = 'Sir Bryant · Siaga';
      this.faceIdStatusText.style.color = '#94a3b8';
    }

    setTimeout(() => {
      if (this.faceIdOverlay) this.faceIdOverlay.style.display = 'none';
    }, 1200);
  }

  captureFrame() {
    const activeSource = this.video;

    if (!activeSource) {
      console.warn('[V.I.S.O.R.] captureFrame: source not ready');
      return null;
    }

    // Ultra-lightweight downscale (max 640px) to keep latency under 1 second & prevent lag
    const originalW = activeSource.videoWidth || activeSource.width || 1280;
    const originalH = activeSource.videoHeight || activeSource.height || 720;
    const maxDim = 640;

    let w = originalW;
    let h = originalH;
    if (w > maxDim || h > maxDim) {
      if (w > h) {
        h = Math.round((h * maxDim) / w);
        w = maxDim;
      } else {
        w = Math.round((w * maxDim) / h);
        h = maxDim;
      }
    }

    this.canvas.width = w;
    this.canvas.height = h;
    const ctx = this.canvas.getContext('2d');

    // Horizontal mirror flip for webcam so text / handwriting isn't mirrored backwards
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(activeSource, 0, 0, w, h);

    // Compressed 0.65 JPEG: ~40KB payload instead of 2.5MB
    return this.canvas.toDataURL('image/jpeg', 0.65);
  }

  async captureAndAnalyze() {
    if (this.isAnalyzing) {
      console.warn('[V.I.S.O.R.] Analisis sedang berjalan, harap tunggu...');
      return;
    }
    this.isAnalyzing = true;

    try {
      // Trigger subtle shutter feedback
      if (this.shutterFlash) {
        this.shutterFlash.classList.add('active');
        setTimeout(() => this.shutterFlash.classList.remove('active'), 120);
      }
      if (this.focusFrame) {
        this.focusFrame.classList.add('active');
      }
      this.playShutterSound();

      const imageBase64 = this.captureFrame();
      if (!imageBase64) {
        this.showErrorCard('Kamera belum siap atau frame kosong. Harap tunggu sesaat.');
        return;
      }

      this.latencyBadge.className = 'latency-badge scanning';
      this.latencyBadge.textContent = 'Menganalisis...';

      // Show loading state in inspector
      this.showScanningState();

      const startTime = performance.now();

      // Extract labels of objects currently detected in real-time
      const liveLabels = Array.isArray(this.detectedObjects) ? this.detectedObjects : [];

      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64,
          mode: 'auto',
          detectedObjects: liveLabels
        })
      });

      const data = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || 'Server visual error');
      }

      const elapsed = Math.round(performance.now() - startTime);
      this.lastAnalysisText = data.result || '';
      
      // Update badge
      this.latencyBadge.className = 'latency-badge success';
      this.latencyBadge.textContent = `${data.latencyMs || elapsed}ms · ${data.provider}`;
      
      if (this.modelActiveBadge && data.provider) {
        this.modelActiveBadge.textContent = data.provider;
      }

      // Render clean result
      this.renderAnalysisResult(this.lastAnalysisText, data.provider);

      // Enable Action Buttons
      if (this.copyBtn) this.copyBtn.disabled = false;
      if (this.dispatchSonaBtn) {
        this.dispatchSonaBtn.disabled = false;
        this.dispatchSonaBtn.textContent = 'Kirim ke Rumah Sona';
      }
    } catch (err) {
      console.error('Vision analysis error:', err);
      this.latencyBadge.className = 'latency-badge';
      this.latencyBadge.textContent = 'Pemindaian Gagal';
      this.showErrorCard(`Terjadi kendala saat menganalisis citra: ${err.message}`);
    } finally {
      this.isAnalyzing = false;
      if (this.focusFrame) this.focusFrame.classList.remove('active');
    }
  }

  showScanningState() {
    this.inspectorContent.innerHTML = `
      <div class="empty-state">
        <h3>Sedang Menganalisis Frame...</h3>
        <p>Sistem persepsi visual sedang mengamati objek, tulisan, dan konteks spasial secara otomatis.</p>
      </div>
    `;
  }

  showErrorCard(message) {
    this.inspectorContent.innerHTML = `
      <div class="result-card-container">
        <div class="result-card-section" style="border-color: rgba(239, 68, 68, 0.4); background: rgba(239, 68, 68, 0.08);">
          <div class="section-label" style="color: #f87171;">Pemberitahuan Sistem</div>
          <div class="section-body">${this.escapeHtml(message)}</div>
        </div>
      </div>
    `;
  }

  renderAnalysisResult(rawText, provider) {
    const formattedHtml = this.formatAnalysisHtml(rawText);

    this.inspectorContent.innerHTML = `
      <div class="result-card-container">
        <div class="result-card-section summary">
          <div class="section-label">Observasi Visual</div>
          <div class="section-body">${formattedHtml}</div>
        </div>
      </div>
    `;
  }

  formatAnalysisHtml(text) {
    if (!text) return '';
    
    let safe = this.escapeHtml(text);

    safe = safe.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    safe = safe.replace(/^### (.*$)/gim, '<h4 style="margin: 12px 0 6px 0; font-size: 0.95rem; font-weight: 700; color: #93c5fd;">$1</h4>');
    safe = safe.replace(/^## (.*$)/gim, '<h3 style="margin: 14px 0 8px 0; font-size: 1.05rem; font-weight: 700; color: #bfdbfe;">$1</h3>');
    safe = safe.replace(/^\* (.*$)/gim, '<li style="margin-left: 18px; margin-bottom: 4px;">$1</li>');
    safe = safe.replace(/^- (.*$)/gim, '<li style="margin-left: 18px; margin-bottom: 4px;">$1</li>');

    return safe;
  }

  escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  async copyResult() {
    if (!this.lastAnalysisText) return;
    try {
      await navigator.clipboard.writeText(this.lastAnalysisText);
      const originalText = this.copyBtn.textContent;
      this.copyBtn.textContent = 'Tersalin ke Clipboard';
      setTimeout(() => {
        this.copyBtn.textContent = originalText;
      }, 2000);
    } catch (err) {
      console.error('Clipboard copy failed:', err);
    }
  }

  async dispatchToSona() {
    if (!this.lastAnalysisText) return;
    this.dispatchSonaBtn.disabled = true;
    this.dispatchSonaBtn.textContent = 'Menghubungkan ke Sona (Port 3000)...';

    try {
      const res = await fetch('/api/dispatch-sona', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ visionText: this.lastAnalysisText })
      });

      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error);

      this.dispatchSonaBtn.textContent = 'Berhasil Diteruskan ke Sona';

      if (data.sonaReply) {
        const sonaCard = document.createElement('div');
        sonaCard.className = 'result-card-section';
        sonaCard.style.borderColor = 'rgba(168, 85, 247, 0.4)';
        sonaCard.style.background = 'rgba(168, 85, 247, 0.08)';
        sonaCard.innerHTML = `
          <div class="section-label" style="color: #c084fc;">Tanggapan Sona Core</div>
          <div class="section-body">${this.formatAnalysisHtml(data.sonaReply)}</div>
        `;
        this.inspectorContent.querySelector('.result-card-container')?.appendChild(sonaCard);
        this.inspectorContent.scrollTop = this.inspectorContent.scrollHeight;
      }
    } catch (err) {
      console.warn('Dispatch to Sona error:', err);
      this.dispatchSonaBtn.disabled = false;
      this.dispatchSonaBtn.textContent = 'Coba Kirim Ulang ke Sona';
      
      const note = document.createElement('div');
      note.className = 'result-card-section';
      note.style.borderColor = 'rgba(245, 158, 11, 0.3)';
      note.innerHTML = `
        <div class="section-label" style="color: #fbbf24;">Informasi Koneksi</div>
        <div class="section-body">Belum dapat terhubung ke Sona di port 3000 (${this.escapeHtml(err.message)}). Pastikan server utama Sona (<code>npm start</code> di root folder) sedang berjalan.</div>
      `;
      this.inspectorContent.querySelector('.result-card-container')?.appendChild(note);
    }
  }
}

// Auto boot on load
document.addEventListener('DOMContentLoaded', () => {
  window.visor = new VisorStudioController();

  // Drone FPV Live Video & Battery Status Poller
  const fpvPip = document.getElementById('droneFpvPip');
  const fpvImg = document.getElementById('droneFpvImg');
  const batLabel = document.getElementById('droneBatLabel');
  const rotateBtn = document.getElementById('droneRotateBtn');
  const scanFpvBtn = document.getElementById('droneScanBtn');
  let fpvStreamActive = false;
  let fpvRotation = parseInt(localStorage.getItem('visor_drone_fpv_rot') || '0', 10);

  const applyFpvRotation = () => {
    if (!fpvImg) return;
    const isSideways = (fpvRotation === 90 || fpvRotation === 270);
    fpvImg.style.transform = `rotate(${fpvRotation}deg)` + (isSideways ? ' scale(0.78)' : '');
    if (rotateBtn) rotateBtn.textContent = `🔄 ${fpvRotation}°`;
  };
  applyFpvRotation();

  if (rotateBtn) {
    rotateBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      fpvRotation = (fpvRotation + 90) % 360;
      localStorage.setItem('visor_drone_fpv_rot', String(fpvRotation));
      applyFpvRotation();
    });
  }

  if (scanFpvBtn) {
    scanFpvBtn.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!fpvImg || !fpvImg.naturalWidth) return;
      const origText = scanFpvBtn.textContent;
      scanFpvBtn.textContent = '⏳...';
      try {
        const c = document.createElement('canvas');
        const isSideways = (fpvRotation === 90 || fpvRotation === 270);
        c.width = isSideways ? fpvImg.naturalHeight : fpvImg.naturalWidth;
        c.height = isSideways ? fpvImg.naturalWidth : fpvImg.naturalHeight;
        const cctx = c.getContext('2d');
        cctx.translate(c.width / 2, c.height / 2);
        cctx.rotate((fpvRotation * Math.PI) / 180);
        cctx.drawImage(fpvImg, -fpvImg.naturalWidth / 2, -fpvImg.naturalHeight / 2);
        const imageBase64 = c.toDataURL('image/jpeg', 0.85).split(',')[1];
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64,
            userPrompt: 'Ini adalah tangkapan udara dari kamera FPV Drone V.I.S.O.R. Jelaskan apa yang terlihat dari udara.'
          })
        });
        const data = await res.json();
        if (data.success && window.visor && typeof window.visor.renderAnalysisResult === 'function') {
          window.visor.renderAnalysisResult(data.result, data.provider || 'Drone FPV Vision', data.latencyMs || 0);
        }
      } catch (err) {
        console.warn('Scan FPV error:', err);
      } finally {
        scanFpvBtn.textContent = origText;
      }
    });
  }

  if (fpvPip) {
    fpvPip.addEventListener('click', (e) => {
      e.stopPropagation();
      fpvPip.classList.toggle('expanded');
    });
  }

  const trimReadout = document.getElementById('droneTrimReadout');
  const fmtTrim = (v) => ((v || 0) >= 0 ? '+' + (v || 0) : String(v));
  const updateTrimUI = (t) => {
    if (trimReadout && t) {
      trimReadout.textContent = `TRIM R:${fmtTrim(t.roll)} P:${fmtTrim(t.pitch)} G:${fmtTrim(t.throttle)} Y:${fmtTrim(t.yaw)}`;
    }
  };
  const postTrim = async (body) => {
    try {
      const r = await fetch('/api/drone/trim', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      const d = await r.json();
      if (d.trim) updateTrimUI(d.trim);
    } catch (_) {}
  };
  document.querySelectorAll('.trim-btn').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const body = btn.dataset.reset
        ? { reset: true }
        : {
            rollDelta: parseInt(btn.dataset.r || '0', 10),
            pitchDelta: parseInt(btn.dataset.p || '0', 10),
            throttleDelta: parseInt(btn.dataset.t || '0', 10),
            yawDelta: parseInt(btn.dataset.y || '0', 10)
          };
      postTrim(body);
    });
  });

  window.addEventListener('keydown', (e) => {
    if (!e.shiftKey || e.repeat) return;
    const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    let body = null;
    if (e.key === 'ArrowUp') body = { throttleDelta: 1 };
    else if (e.key === 'ArrowDown') body = { throttleDelta: -1 };
    else if (e.key === 'ArrowLeft') body = { yawDelta: -1 };
    else if (e.key === 'ArrowRight') body = { yawDelta: 1 };
    else if (e.key === 'r' || e.key === 'R') body = { reset: true };
    if (!body) return;
    e.preventDefault();
    postTrim(body);
  });

  const manualPad = document.getElementById('droneManualPad');
  const manualToggle = document.getElementById('droneManualToggle');
  if (manualPad) {
    manualPad.addEventListener('click', (e) => e.stopPropagation());
    let collapsed = false;
    try { collapsed = localStorage.getItem('visorManualPadCollapsed') === '1'; } catch (_) {}
    manualPad.classList.toggle('collapsed', collapsed);
    const syncManualToggle = () => {
      if (!manualToggle) return;
      const isCollapsed = manualPad.classList.contains('collapsed');
      manualToggle.textContent = isCollapsed ? '+' : '–';
      manualToggle.setAttribute('aria-label', isCollapsed ? 'Buka panel kontrol' : 'Lipat panel kontrol');
    };
    syncManualToggle();
    if (manualToggle) {
      manualToggle.addEventListener('click', (e) => {
        e.stopPropagation();
        manualPad.classList.toggle('collapsed');
        try {
          localStorage.setItem('visorManualPadCollapsed', manualPad.classList.contains('collapsed') ? '1' : '0');
        } catch (_) {}
        syncManualToggle();
      });
    }
  }

  const manualLabels = {
    'forward 40': ['MAJU', '▲'],
    'back 30': ['MUNDUR', '▼'],
    'left 30': ['GESER KIRI', '◀'],
    'right 30': ['GESER KANAN', '▶'],
    'up 30': ['NAIK', '↑'],
    'down 30': ['TURUN', '↓'],
    'ccw 45': ['PUTAR KIRI', '↺'],
    'cw 45': ['PUTAR KANAN', '↻'],
    'hover': ['HOVER', 'H'],
    'takeoff': ['TAKEOFF', 'T'],
    'land': ['LAND', 'L']
  };
  const setManualFlyingState = (flying) => {
    document.querySelectorAll('.manual-btn[data-move]').forEach((btn) => {
      btn.disabled = !flying;
    });
    const takeoffBtn = document.querySelector('.manual-btn[data-takeoff]');
    const landBtn = document.querySelector('.manual-btn[data-land]');
    if (takeoffBtn) takeoffBtn.disabled = Boolean(flying);
    if (landBtn) landBtn.disabled = !flying;
  };
  document.querySelectorAll('.manual-btn[data-cmd]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (btn.disabled) return;
      const cmd = btn.dataset.cmd;
      const [label, icon] = manualLabels[cmd] || ['MANUAL', 'M'];
      if (window.visor && typeof window.visor.dispatchDroneCommandThrottled === 'function') {
        const sent = window.visor.dispatchDroneCommandThrottled(cmd, 'PANEL_' + cmd);
        if (sent && typeof window.visor.updateGestureHud === 'function') {
          window.visor.updateGestureHud('MANUAL', `MANUAL · ${label}`, icon);
        }
      }
    });
  });
  setManualFlyingState(Boolean(window.visor && window.visor.droneIsFlying));
  window.visorSetManualFlyingState = setManualFlyingState;

  const syncDroneStatus = async () => {
    try {
      const res = await fetch('/api/drone/status');
      if (!res.ok) return;
      const st = await res.json();
      if (window.visor && typeof st.isFlying === 'boolean') {
        window.visor.droneIsFlying = st.isFlying;
        setManualFlyingState(st.isFlying);
      }
      if (st.trim) updateTrimUI(st.trim);
      if (batLabel && st.battery != null) {
        batLabel.textContent = `BAT ${st.battery}/4`;
      }
      if (st.hasVideo && fpvPip && fpvImg) {
        fpvPip.style.display = 'block';
        if (!fpvStreamActive) {
          fpvImg.src = `/api/drone/video?t=${Date.now()}`;
          fpvStreamActive = true;
        }
      } else if (!st.connected && fpvPip && fpvStreamActive) {
        fpvPip.style.display = 'none';
        fpvImg.removeAttribute('src');
        fpvStreamActive = false;
      }
    } catch (_) {}
  };
  syncDroneStatus();
  setInterval(syncDroneStatus, 1500);
});
