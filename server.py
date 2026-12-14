#!/usr/bin/env python3
"""
V.I.S.O.R. (Visual Intelligence & Spatial Observation Recon)
Vision Engine of Sona AI - Monorepo Subsystem
Zero External Dependencies Required (Python 3 Standard Library)
"""

import os
import sys
import json
import time
import base64
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

try:
    from kai_drone import KaiDroneController
    kai_drone_ctrl = KaiDroneController.get_instance()
except Exception as _e:
    print(f"Notice: kai_drone not imported: {_e}")
    kai_drone_ctrl = None

PORT = 4000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")

# Parse .env natively (checks visor/.env then parent ../.env)
def load_env():
    env_paths = [
        os.path.join(BASE_DIR, ".env"),
        os.path.join(os.path.dirname(BASE_DIR), ".env")
    ]
    for env_file in env_paths:
        if os.path.exists(env_file):
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        if key not in os.environ:
                            os.environ[key] = val

load_env()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
SONA_CORE_URL = os.environ.get("SONA_CORE_URL", "http://localhost:3000")

# Browser origins allowed to call the API. Override with a comma-separated
# VISOR_ALLOWED_ORIGINS env var. Requests with no Origin header (curl, native
# clients, same-origin <img>) are still allowed; cross-site browser calls are not.
DEFAULT_ALLOWED_ORIGINS = {
    "http://localhost:4000",
    "http://127.0.0.1:4000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
}
ALLOWED_ORIGINS = {
    o.strip() for o in os.environ.get("VISOR_ALLOWED_ORIGINS", "").split(",") if o.strip()
} or DEFAULT_ALLOWED_ORIGINS

# Primary and Fallback Models verified on Google Gemini API
VISION_MODELS = [
    {"name": "Gemini Flash Lite (Ultra-Fast)", "id": "gemini-flash-lite-latest"},
    {"name": "Gemini 3.5 Flash Lite", "id": "gemini-3.5-flash-lite"},
    {"name": "Gemini 2.5 Flash Lite", "id": "gemini-2.5-flash-lite"},
    {"name": "Gemini 3.8 Flash", "id": "gemini-3.8-flash"}
]

def call_gemini_vision(base64_img: str, prompt_text: str, model_id: str) -> str:
    """Send base64 frame to Gemini API using native urllib (Zero pip dependencies)."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY tidak ditemukan di .env. Pastikan ada GEMINI_API_KEY di file .env Sona.")

    # Clean pure base64
    pure_b64 = base64_img.split(",", 1)[-1] if "," in base64_img else base64_img

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={GEMINI_API_KEY}"
    
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt_text},
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": pure_b64
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 250
        }
    }

    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=12) as resp:
        res_data = json.loads(resp.read().decode("utf-8"))
        candidates = res_data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                return parts[0].get("text", "Tidak ada deskripsi visual yang dihasilkan.")
        return "Tidak dapat mengenali objek dalam frame."

def analyze_vision_cascade(base64_img: str, prompt_text: str):
    """Try models in sequence for maximum speed and 100% uptime."""
    last_err = None
    for model in VISION_MODELS:
        try:
            print(f"👁️ [V.I.S.O.R. Vision] Memindai frame via {model['name']} ({model['id']})...")
            result = call_gemini_vision(base64_img, prompt_text, model["id"])
            return result, model["name"]
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", errors="ignore")
            print(f"⚠️ [V.I.S.O.R.] {model['name']} gagal [{e.code}]: {err_msg[:120]}... Mencoba model berikutnya.")
            last_err = f"HTTP {e.code}: {err_msg}"
        except Exception as e:
            print(f"⚠️ [V.I.S.O.R.] {model['name']} error: {str(e)}. Mencoba model berikutnya.")
            last_err = str(e)
            
    raise RuntimeError(f"Semua provider vision gagal. Error terakhir: {last_err}")


class VisorStudioHTTPHandler(SimpleHTTPRequestHandler):
    """Lightweight HTTP Handler serving both the UI and REST endpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=PUBLIC_DIR, **kwargs)

    def end_headers(self):
        # Force browser to always fetch fresh static files (no stale cache)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def _origin_allowed(self):
        origin = self.headers.get("Origin")
        return not origin or origin in ALLOWED_ORIGINS

    def do_OPTIONS(self):
        if not self._origin_allowed():
            self.send_json_response(403, {"error": "Origin not allowed"})
            return
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def send_cors_headers(self):
        origin = self.headers.get("Origin")
        if origin and origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_GET(self):
        path_only = self.path.split("?")[0]
        if path_only.startswith("/api/") and not self._origin_allowed():
            self.send_json_response(403, {"error": "Origin not allowed"})
            return
        if path_only == "/api/drone/status":
            status = kai_drone_ctrl.get_status() if kai_drone_ctrl else {"connected": False, "hasVideo": False}
            self.send_json_response(200, status)
            return
        if path_only == "/api/drone/video":
            self.handle_drone_video()
            return
        super().do_GET()

    def handle_drone_video(self):
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        last_seq = -1
        try:
            while True:
                if not kai_drone_ctrl:
                    time.sleep(0.5)
                    continue
                with kai_drone_ctrl.video_cond:
                    if kai_drone_ctrl.frame_seq == last_seq:
                        kai_drone_ctrl.video_cond.wait(timeout=0.5)
                    frame = kai_drone_ctrl.latest_jpeg_frame
                    seq = kai_drone_ctrl.frame_seq

                if frame and seq != last_seq:
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + frame + b"\r\n")
                    self.wfile.flush()
                else:
                    time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_POST(self):
        if not self._origin_allowed():
            self.send_json_response(403, {"error": "Origin not allowed"})
            return
        path_only = self.path.split("?")[0]
        if path_only == "/api/analyze":
            self.handle_analyze()
        elif path_only == "/api/dispatch-sona":
            self.handle_dispatch_sona()
        elif path_only == "/api/drone/command":
            self.handle_drone_command()
        elif path_only == "/api/drone/trim":
            self.handle_drone_trim()
        else:
            self.send_error(404, "Endpoint not found")

    def handle_drone_trim(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            if kai_drone_ctrl:
                trim_state = kai_drone_ctrl.set_trim(
                    roll_delta=payload.get("rollDelta", 0),
                    pitch_delta=payload.get("pitchDelta", 0),
                    throttle_delta=payload.get("throttleDelta", 0),
                    yaw_delta=payload.get("yawDelta", 0),
                    reset=bool(payload.get("reset", False))
                )
                self.send_json_response(200, {"success": True, "trim": trim_state})
            else:
                self.send_json_response(503, {"error": "Drone controller inactive"})
        except Exception as e:
            self.send_json_response(500, {"error": str(e)})

    def handle_drone_command(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            cmd = payload.get("command", "")
            force = bool(payload.get("force", False))
            print(f"🛸 [V.I.S.O.R. Drone] Perintah gestur diterima: \"{cmd}\" (force={force})")
            result = {"success": True}
            if kai_drone_ctrl and cmd:
                result = kai_drone_ctrl.execute_command(cmd, force=force)
            self.send_json_response(200, {
                "success": result.get("success", True),
                "command": cmd,
                "action": result.get("action"),
                "ignored": bool(result.get("ignored", False)),
                "error": result.get("error")
            })
        except Exception as e:
            self.send_json_response(500, {"error": str(e)})

    def handle_analyze(self):
        start_time = time.time()
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            payload = json.loads(body_bytes.decode("utf-8"))

            base64_img = payload.get("imageBase64", "")
            mode = payload.get("mode", "tactical")
            user_prompt = payload.get("userPrompt", "")

            if not base64_img:
                self.send_json_response(400, {"error": "Missing imageBase64 data"})
                return

            detected_objs = payload.get("detectedObjects", [])
            objs_hint = f"Objek yang terdeteksi di kamera: {', '.join(detected_objs)}.\n" if detected_objs else ""

            # Structured discrete multi-object perception
            prompt = (
                "Kamu adalah V.I.S.O.R., sistem persepsi visual dan deteksi spasial cerdas.\n"
                f"{objs_hint}"
                "Tugas: Pisahkan pengamatan menjadi elemen-elemen mandiri secara objektif:\n"
                "1. Manusia: Identifikasi keberadaan manusia (gestur/posisi singkat jika ada).\n"
                "2. Setiap Objek / Benda: Sebutkan benda/barang fisik yang tampak di kamera secara terpisah (jangan disatukan dengan manusia).\n"
                "Format Jawaban (Maksimal 3-4 baris, padat & to the point):\n"
                "- Manusia: [Status / gestur manusia jika tampak, atau 'Tidak terdeteksi']\n"
                "- Objek 1: [Nama spesifik benda & detailnya]\n"
                "- Objek 2: [Benda lain yang tampak, jika ada]"
            )

            if user_prompt:
                prompt += f"\n\nInstruksi Khusus: \"{user_prompt}\""

            # Execute vision
            text_result, provider_name = analyze_vision_cascade(base64_img, prompt)
            latency_ms = int((time.time() - start_time) * 1000)

            self.send_json_response(200, {
                "success": True,
                "result": text_result,
                "provider": provider_name,
                "latencyMs": latency_ms,
                "engine": "Python 3 Core"
            })
        except Exception as e:
            print(f"❌ [V.I.S.O.R. Handler Error]: {e}")
            self.send_json_response(500, {"error": str(e)})

    def handle_dispatch_sona(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            payload = json.loads(body_bytes.decode("utf-8"))
            vision_text = payload.get("visionText", "")

            if not vision_text:
                self.send_json_response(400, {"error": "Missing visionText"})
                return

            print(f"📡 [V.I.S.O.R.] Meneruskan laporan visual ke Rumah Sona di {SONA_CORE_URL}...")
            
            # Forward to Sona Core Bridge
            sona_req = urllib.request.Request(
                f"{SONA_CORE_URL}/api/chat",
                data=json.dumps({
                    "message": f"[LAPORAN MATA V.I.S.O.R.]:\n{vision_text}\n\nMohon analisis tindak lanjutnya."
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )

            try:
                with urllib.request.urlopen(sona_req, timeout=8) as s_resp:
                    s_data = json.loads(s_resp.read().decode("utf-8"))
                    sona_reply = s_data.get("reply", "Laporan telah diterima oleh Rumah Sona.")
            except Exception as se:
                sona_reply = f"Laporan visual berhasil disiapkan, namun koneksi ke Sona Core (port 3000) belum tersambung: {str(se)}"

            self.send_json_response(200, {
                "success": True,
                "sonaReply": sona_reply
            })
        except Exception as e:
            self.send_json_response(500, {"error": str(e)})

    def send_json_response(self, code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_server():
    server_address = ("", PORT)
    httpd = ThreadingHTTPServer(server_address, VisorStudioHTTPHandler)
    print("=" * 60)
    print("  🚀 V.I.S.O.R. // Python Visual Intelligence Subsystem")
    print(f"  🌐 Studio UI : http://localhost:{PORT}")
    print(f"  🧠 Sona Link : {SONA_CORE_URL}")
    print("  ⚡ Engine    : Python Native (Integrated in Sona Monorepo)")
    print("=" * 60)
    print("Tekan Ctrl + C untuk mematikan server.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 V.I.S.O.R. Python Engine dinonaktifkan.")
        sys.exit(0)

if __name__ == "__main__":
    run_server()

