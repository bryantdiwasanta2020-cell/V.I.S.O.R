#!/usr/bin/env python3
"""
V.I.S.O.R. (Visual Intelligence & Spatial Observation Recon)
Python Core Engine - Zero External Dependencies Required
Runs out of the box with standard library Python 3.10+
"""

import os
import sys
import json
import time
import base64
import urllib.request
import urllib.error
from http.server import HTTPServer, SimpleHTTPRequestHandler

PORT = 4000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")

# Parse .env natively without python-dotenv
def load_env():
    env_file = os.path.join(BASE_DIR, ".env")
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
        raise ValueError("GEMINI_API_KEY is not configured in .env")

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
            print(f"👁️ [V.I.S.O.R. Python] Memindai frame via {model['name']} ({model['id']})...")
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

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_POST(self):
        if self.path == "/api/analyze":
            self.handle_analyze()
        elif self.path == "/api/dispatch-sona":
            self.handle_dispatch_sona()
        else:
            self.send_error(404, "Endpoint not found")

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

            # Concise, professional prompts
            if mode == "sketch":
                prompt = (
                    "Kamu adalah V.I.S.O.R., asisten persepsi visual untuk Sir Bryant.\n"
                    "Tugas: Baca catatan tulisan tangan, dokumen, atau sketsa di gambar ini secara singkat & jelas.\n"
                    "Format (Maksimal 3-4 baris):\n"
                    "- Ringkasan: [1 kalimat jelas]\n"
                    "- Detail Penting: [Tulisan / komponen yang terbaca]"
                )
            elif mode == "presence":
                prompt = (
                    "Kamu adalah V.I.S.O.R., asisten persepsi visual untuk Sir Bryant.\n"
                    "Tugas: Sapa Sir Bryant dengan ramah ('Halo Sir Bryant...') dan laporkan postur/gestur singkat dalam 1-2 baris."
                )
            else: # tactical / general
                prompt = (
                    "Kamu adalah V.I.S.O.R., asisten observasi visual cerdas untuk Sir Bryant.\n"
                    "Tugas: Jelaskan objek atau tampilan layar di gambar ini secara padat dan to the point.\n"
                    "Format (Maksimal 3 baris):\n"
                    "- Objek: [Nama benda/layar]\n"
                    "- Detail: [Merk/teks/detail penting]"
                )

            if user_prompt:
                prompt += f"\n\nInstruksi Khusus dari Sir Bryant: \"{user_prompt}\""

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
    httpd = HTTPServer(server_address, VisorStudioHTTPHandler)
    print("=" * 60)
    print("  🚀 V.I.S.O.R. // Python Visual Intelligence Subsystem")
    print(f"  🌐 Studio UI : http://localhost:{PORT}")
    print(f"  🧠 Sona Link : {SONA_CORE_URL}")
    print("  ⚡ Engine    : Python Native (Zero Extra Dependencies)")
    print("=" * 60)
    print("Tekan Ctrl + C untuk mematikan server.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 V.I.S.O.R. Python Engine dinonaktifkan.")
        sys.exit(0)

if __name__ == "__main__":
    run_server()

