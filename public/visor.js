/**
 * V.I.S.O.R. (Visual Intelligence & Spatial Observation Recon)
 * Studio Vision Client Controller
 */

class VisorStudioController {
  constructor() {
    // DOM Elements
    this.video = document.getElementById('webcam');
    this.canvas = document.getElementById('snapshotCanvas');
    this.scanBtn = document.getElementById('scanBtn');
    this.shutterFlash = document.getElementById('shutterFlash');
    this.focusFrame = document.getElementById('focusFrame');
    this.cameraStatusDot = document.getElementById('cameraStatusDot');
    this.cameraStatusText = document.getElementById('cameraStatusText');
    this.cameraResBadge = document.getElementById('cameraResBadge');
    this.modelActiveBadge = document.getElementById('modelActiveBadge');
    this.latencyBadge = document.getElementById('latencyBadge');
    this.inspectorContent = document.getElementById('inspectorContent');
    this.copyBtn = document.getElementById('copyBtn');
    this.dispatchSonaBtn = document.getElementById('dispatchSonaBtn');

    this.currentMode = 'tactical';
    this.isAnalyzing = false;
    this.lastAnalysisText = '';
    this.audioCtx = null;

    this.initAudio();
    this.bindEvents();
    this.initCamera();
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
        if (this.cameraResBadge) this.cameraResBadge.textContent = `${w} × ${h} HD`;
        if (this.cameraStatusDot) {
          this.cameraStatusDot.className = 'pulse-dot green';
        }
        if (this.cameraStatusText) {
          this.cameraStatusText.textContent = `FaceTime HD · Siaga`;
        }
      };
    } catch (err) {
      console.error('Camera initialization error:', err);
      if (this.cameraStatusDot) this.cameraStatusDot.className = 'pulse-dot red';
      if (this.cameraStatusText) this.cameraStatusText.textContent = 'Kamera Terblokir / Tidak Ditemukan';
      this.showErrorCard(`Gagal mengakses kamera MacBook (${err.message}). Pastikan izin kamera browser sudah diberikan di System Settings / Pengaturan Browser.`);
    }
  }

  bindEvents() {
    // Mode selector chips
    document.querySelectorAll('.mode-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.mode-chip').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.currentMode = btn.getAttribute('data-mode') || 'tactical';
      });
    });

    // Scan Button
    if (this.scanBtn) {
      this.scanBtn.addEventListener('click', () => this.captureAndAnalyze());
    }

    // Spacebar shortcut
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !e.target.matches('input, textarea, button')) {
        e.preventDefault();
        this.captureAndAnalyze();
      }
    });

    // Copy Result Button
    if (this.copyBtn) {
      this.copyBtn.addEventListener('click', () => this.copyResult());
    }

    // Dispatch to Sona Core Bridge Button
    if (this.dispatchSonaBtn) {
      this.dispatchSonaBtn.addEventListener('click', () => this.dispatchToSona());
    }
  }

  captureFrame() {
    if (!this.video || !this.video.videoWidth) return null;

    // Ultra-lightweight downscale (max 640px) to keep latency under 1 second & prevent lag
    const originalW = this.video.videoWidth;
    const originalH = this.video.videoHeight;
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

    // Horizontal mirror flip so text / handwriting isn't mirrored backwards
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(this.video, 0, 0, w, h);

    // Compressed 0.65 JPEG: ~40KB payload instead of 2.5MB
    return this.canvas.toDataURL('image/jpeg', 0.65);
  }

  async captureAndAnalyze() {
    if (this.isAnalyzing) return;
    this.isAnalyzing = true;

    // Trigger subtle shutter feedback
    if (this.shutterFlash) {
      this.shutterFlash.classList.add('active');
      setTimeout(() => this.shutterFlash.classList.remove('active'), 100);
    }
    if (this.focusFrame) {
      this.focusFrame.classList.add('active');
    }
    this.playShutterSound();

    const imageBase64 = this.captureFrame();
    if (!imageBase64) {
      this.showErrorCard('Kamera belum siap atau frame kosong. Harap tunggu sesaat.');
      this.isAnalyzing = false;
      if (this.focusFrame) this.focusFrame.classList.remove('active');
      return;
    }

    this.scanBtn.disabled = true;
    this.latencyBadge.className = 'latency-badge scanning';
    this.latencyBadge.textContent = 'Menganalisis Citra...';

    // Show loading state in inspector
    this.showScanningState();

    const startTime = performance.now();

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64,
          mode: this.currentMode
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
        this.dispatchSonaBtn.innerHTML = '<span>📡</span> Kirim ke Rumah Sona';
      }
    } catch (err) {
      console.error('Vision analysis error:', err);
      this.latencyBadge.className = 'latency-badge';
      this.latencyBadge.textContent = 'Pemindaian Gagal';
      this.showErrorCard(`Terjadi kendala saat menganalisis citra: ${err.message}`);
    } finally {
      this.isAnalyzing = false;
      this.scanBtn.disabled = false;
      if (this.focusFrame) this.focusFrame.classList.remove('active');
    }
  }

  showScanningState() {
    this.inspectorContent.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon" style="animation: pulse 1s infinite alternate;">✦</div>
        <h3>Sedang Menganalisis Frame...</h3>
        <p>Model Vision sedang membaca objek, tulisan, dan konteks spasial di hadapan kamera.</p>
      </div>
    `;
  }

  showErrorCard(message) {
    this.inspectorContent.innerHTML = `
      <div class="result-card-container">
        <div class="result-card-section" style="border-color: rgba(239, 68, 68, 0.4); background: rgba(239, 68, 68, 0.08);">
          <div class="section-label" style="color: #f87171;">⚠️ Pemberitahuan Sistem</div>
          <div class="section-body">${this.escapeHtml(message)}</div>
        </div>
      </div>
    `;
  }

  renderAnalysisResult(rawText, provider) {
    // Parse markdown-style headers and bullet points cleanly
    const formattedHtml = this.formatAnalysisHtml(rawText);

    this.inspectorContent.innerHTML = `
      <div class="result-card-container">
        <div class="result-card-section summary">
          <div class="section-label">✦ Observasi Langsung</div>
          <div class="section-body">${formattedHtml}</div>
        </div>
      </div>
    `;
  }

  formatAnalysisHtml(text) {
    if (!text) return '';
    
    // Clean escape
    let safe = this.escapeHtml(text);

    // Format bold text **text**
    safe = safe.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Format headers ### Title or ## Title
    safe = safe.replace(/^### (.*$)/gim, '<h4 style="margin: 12px 0 6px 0; font-size: 0.95rem; font-weight: 700; color: #93c5fd;">$1</h4>');
    safe = safe.replace(/^## (.*$)/gim, '<h3 style="margin: 14px 0 8px 0; font-size: 1.05rem; font-weight: 700; color: #bfdbfe;">$1</h3>');

    // Format bullet points
    safe = safe.replace(/^\* (.*$)/gim, '<li style="margin-left: 18px; margin-bottom: 4px;">$1</li>');
    safe = safe.replace(/^- (.*$)/gim, '<li style="margin-left: 18px; margin-bottom: 4px;">$1</li>');

    // Wrap multiple lines in paragraphs cleanly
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
      const originalText = this.copyBtn.innerHTML;
      this.copyBtn.innerHTML = '<span>✓</span> Tersalin ke Clipboard';
      setTimeout(() => {
        this.copyBtn.innerHTML = originalText;
      }, 2000);
    } catch (err) {
      console.error('Clipboard copy failed:', err);
    }
  }

  async dispatchToSona() {
    if (!this.lastAnalysisText) return;
    this.dispatchSonaBtn.disabled = true;
    this.dispatchSonaBtn.innerHTML = '<span>⏳</span> Menghubungkan ke Sona (Port 3000)...';

    try {
      const res = await fetch('/api/dispatch-sona', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ visionText: this.lastAnalysisText })
      });

      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error);

      this.dispatchSonaBtn.innerHTML = '<span>✓</span> Berhasil Diteruskan ke Sona';

      if (data.sonaReply) {
        // Append Sona's executive feedback card
        const sonaCard = document.createElement('div');
        sonaCard.className = 'result-card-section';
        sonaCard.style.borderColor = 'rgba(168, 85, 247, 0.4)';
        sonaCard.style.background = 'rgba(168, 85, 247, 0.08)';
        sonaCard.innerHTML = `
          <div class="section-label" style="color: #c084fc;">✦ Tanggapan Sona Core (AI)</div>
          <div class="section-body">${this.formatAnalysisHtml(data.sonaReply)}</div>
        `;
        this.inspectorContent.querySelector('.result-card-container')?.appendChild(sonaCard);
        this.inspectorContent.scrollTop = this.inspectorContent.scrollHeight;
      }
    } catch (err) {
      console.warn('Dispatch to Sona error:', err);
      this.dispatchSonaBtn.disabled = false;
      this.dispatchSonaBtn.innerHTML = '<span>📡</span> Coba Kirim Ulang ke Sona';
      
      const note = document.createElement('div');
      note.className = 'result-card-section';
      note.style.borderColor = 'rgba(245, 158, 11, 0.3)';
      note.innerHTML = `
        <div class="section-label" style="color: #fbbf24;">ℹ️ Informasi Koneksi</div>
        <div class="section-body">Belum dapat terhubung ke Sona di port 3000 (${this.escapeHtml(err.message)}). Pastikan server utama Sona (<code>npm start</code> di folder AI) sedang berjalan.</div>
      `;
      this.inspectorContent.querySelector('.result-card-container')?.appendChild(note);
    }
  }
}

// Auto boot on load
document.addEventListener('DOMContentLoaded', () => {
  window.visor = new VisorStudioController();
});
