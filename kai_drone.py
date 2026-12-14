#!/usr/bin/env python3
"""
KAI FPV / KY FPV AUTHENTIC HARDWARE CONTROLLER
=============================================
Reverse-Engineered directly from Sir Bryant's KAI FPV mobile capture:
1. HTTP Init (Port 8080): GET /mnt/spiflash/res/dev_desc.txt
2. CTP Handshake (TCP Port 3333): CTP:\n\x00APP_ACCESS...
3. Flight Stream (UDP Port 3456): CC 5A 01 83 09 66 ... 99 74 + CC 5A Heartbeats
Target Drone IP: 192.168.80.1:3456
"""

import os
import json
import socket
import time
import threading
import subprocess
import urllib.request

DRONE_IP = "192.168.80.1"
UDP_PORT = 3456
VIDEO_PORT = 2224
TCP_PORT = 3333
HTTP_PORT = 8080
TRIM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drone_trim.json")
FLIGHT_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drone_flight_state.json")

# Balanced Indoor Flight Tuning (Sweet-spot: strong enough to overcome Optical Flow hold, zero software brake kick)
INDOOR_TILT = 48        # Firm enough to break Optical Flow deadzone cleanly
INDOOR_THROTTLE = 50    # Balanced climb/descend
MANEUVER_DURATION = 0.55
BRAKE_DURATION = 0.0    # Let drone's built-in Optical Flow brake naturally at 128
BRAKE_TILT = 0

STATE_DISARMED = "DISARMED"
STATE_FLYING = "FLYING"
STATE_SAFE_LAND = "SAFE_LAND"
STATE_LANDED = "LANDED"
STATE_UNKNOWN = "UNKNOWN"

SAFE_LAND_MAX_SECONDS = 50.0
SAFE_LAND_SETTLE_SECONDS = 8.0
SAFE_LAND_DESCENT_DELTA = -15
SAFE_LAND_SETTLE_DELTA = -25
SAFE_LAND_PAUSE_DELTA = -20
CLIMB_LIMIT_COUNT = 3
CLIMB_LIMIT_WINDOW = 12.0

class KaiDroneController:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = KaiDroneController()
        return cls._instance

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

        # Live Software Trim (loaded from drone_trim.json if present)
        self.trim_roll = 0
        self.trim_pitch = 0
        self.trim_throttle = 0
        self.trim_yaw = 0
        self._load_trim()

        # Authentic packets from Sir Bryant's KAI FPV capture (100% verified 20-byte protocol)
        # Format: 66 14 [roll] [pitch] [throttle] [yaw] [flags1] [flags2] [00*10] [checksum] 99
        self.packet_heartbeat = bytes.fromhex("cc 5a 01 82 02 36 b7")
        self.packet_resting   = self._calc_dynamic_packet(128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw, 0x00)
        # flags1=0x01 is a one-key takeoff/land TOGGLE, not a dedicated land packet.
        # The two packets are identical on purpose; execute_command() guards which state may send it.
        self.packet_takeoff   = bytes.fromhex("66 14 80 80 80 80 01 00 00 00 00 00 00 00 00 00 00 00 01 99")
        self.packet_land      = bytes.fromhex("66 14 80 80 80 80 01 00 00 00 00 00 00 00 00 00 00 00 01 99")

        # Live Flight State
        self.current_packet = self.packet_resting
        self.roll = 128
        self.pitch = 128
        self.throttle = 128
        self.yaw = 128
        self.cmd = 0x00
        self.is_flying = False
        self.flight_state = STATE_DISARMED
        self.last_land_time = 0.0
        self.last_reported_ip = None

        self.lock = threading.Lock()
        self.running = True
        self.action_reset_timer = None
        self.last_toggle_time = 0.0
        self.safe_land_thread = None
        self.safe_land_stop_event = None
        self.safe_land_confirm_event = None
        self.safe_land_paused = False
        self.climb_events = []
        self._load_flight_state()

        # Live FPV Video State (UDP 2224 JPEG Stream)
        self.latest_jpeg_frame = None
        self.frame_seq = 0
        self.last_video_time = 0.0
        self.battery_level = None
        self.video_cond = threading.Condition()

        # Thread 1: Dynamic Wi-Fi Status Monitor
        self.gw_thread = threading.Thread(target=self._monitor_network_loop, daemon=True)
        self.gw_thread.start()

        # Thread 2: Authentic CTP + HTTP Handshake Engine
        self.handshake_thread = threading.Thread(target=self._auth_handshake_loop, daemon=True)
        self.handshake_thread.start()

        # Thread 3: 25 Hz (40ms) Flight Stream to UDP 3456
        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()

        # Thread 4: Live FPV Video Receiver on UDP 2224
        self.video_thread = threading.Thread(target=self._video_rx_loop, daemon=True)
        self.video_thread.start()
        print("🛸 [KaiDrone] Authentic KAI FPV Controller Active (UDP:3456, Video:2224, TCP:3333, HTTP:8080).")

    def _monitor_network_loop(self):
        while self.running:
            try:
                res = subprocess.run(["ifconfig", "en0"], capture_output=True, text=True, timeout=2)
                current_ip = None
                for line in res.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("inet ") and not line.startswith("inet6 "):
                        parts = line.split()
                        if len(parts) >= 2:
                            current_ip = parts[1]
                            break

                if current_ip and current_ip != self.last_reported_ip:
                    self.last_reported_ip = current_ip
                    if current_ip.startswith("192.168.80."):
                        print(f"\n🛸 [KaiDrone] 🟢 TERHUBUNG KE DRONE! IP Mac: {current_ip} -> Target Drone: {DRONE_IP} (SIAP TERBANG!)")
                    elif current_ip.startswith("192.168.100."):
                        print(f"\n🏠 [KaiDrone] 🟡 Status: Tersambung ke Wi-Fi Rumah ({current_ip}). Pindahkan Wi-Fi ke Drone untuk terbang.")
                    else:
                        print(f"\n🌐 [KaiDrone] Jaringan: {current_ip}")
            except Exception:
                pass
            time.sleep(2)

    def _build_ctp_packet(self, topic, json_payload):
        import json
        topic_bytes = topic.encode("ascii")
        json_bytes = json.dumps(json_payload, separators=(',', ':')).encode("utf-8")
        return b"CTP:" + len(topic_bytes).to_bytes(2, "little") + topic_bytes + len(json_bytes).to_bytes(4, "little") + json_bytes

    def _auth_handshake_loop(self):
        """Continuously maintains HTTP & persistent TCP 3333 CTP session with the drone."""
        pkt_access = self._build_ctp_packet("APP_ACCESS", {"errno": 0, "op": "PUT", "param": {"ver": "3", "type": "0"}})
        pkt_stream = self._build_ctp_packet("OPEN_RT_STREAM", {"op": "PUT", "param": {"format": "0", "w": "640", "h": "480", "fps": "25", "rate": "8000"}})
        pkt_control_mode = self._build_ctp_packet("CONTROL_MODE", {"op": "PUT", "param": {"state": "1"}})
        pkt_ping   = self._build_ctp_packet("CTP_KEEP_ALIVE", {"op": "PUT", "param": {}})
        tcp_sock = None

        while self.running:
            # 1. HTTP dev_desc probe (Koneksi #3)
            try:
                req = urllib.request.Request(
                    f"http://{DRONE_IP}:{HTTP_PORT}/mnt/spiflash/res/dev_desc.txt",
                    headers={"User-Agent": "okhttp/3.8.0", "Connection": "Keep-Alive"}
                )
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    pass
            except Exception:
                pass

            # 2. Persistent CTP TCP Session (Koneksi #2)
            try:
                if tcp_sock is None:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.settimeout(2.5)
                    s.connect((DRONE_IP, TCP_PORT))
                    s.sendall(pkt_access)
                    try:
                        raw_init = s.recv(4096).decode("utf-8", errors="ignore")
                        import re
                        m = re.search(r'"BAT_STATUS".*?"level":"(\d+)"', raw_init)
                        if m:
                            self.battery_level = int(m.group(1))
                    except Exception:
                        pass
                    s.sendall(pkt_stream)
                    try: s.recv(1024)
                    except Exception: pass
                    s.sendall(pkt_control_mode)
                    try: s.recv(256)
                    except Exception: pass
                    self.sock.sendto(pkt_control_mode, (DRONE_IP, UDP_PORT))
                    print("🛸 [KaiDrone] 🕹️ CONTROL_MODE state=1 terkirim (CTP + UDP).")
                    tcp_sock = s
                else:
                    tcp_sock.sendall(pkt_ping)
            except Exception:
                if tcp_sock:
                    try: tcp_sock.close()
                    except Exception: pass
                    tcp_sock = None

            time.sleep(2.0)

    def _video_rx_loop(self):
        """Receives Jieli AC79X UDP 2224 video stream and assembles live JPEG frames."""
        try:
            vsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            vsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            vsock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
            vsock.bind(("", VIDEO_PORT))
            vsock.settimeout(1.0)
        except Exception as e:
            print(f"⚠️ [KaiDrone Video] Could not bind UDP {VIDEO_PORT}: {e}")
            return

        frame_buf = bytearray()
        in_frame = False

        while self.running:
            try:
                pkt, addr = vsock.recvfrom(65535)
                if len(pkt) <= 20:
                    continue

                # Jieli AC79X 20-byte header: pkt[0] == 0x02 indicates JPEG frame data
                if pkt[0] != 0x02:
                    continue
                payload = pkt[20:]

                soi = payload.find(b"\xff\xd8")
                r_eoi = payload.rfind(b"\xff\xd9")

                # Fast-path: complete JPEG inside a single UDP packet (standard for Jieli 640x480)
                if soi != -1 and r_eoi > soi:
                    jpeg_bytes = bytes(payload[soi : r_eoi + 2])
                    frame_buf.clear()
                    in_frame = False
                    if len(jpeg_bytes) > 500:
                        with self.video_cond:
                            self.latest_jpeg_frame = jpeg_bytes
                            self.frame_seq += 1
                            self.last_video_time = time.time()
                            self.video_cond.notify_all()
                    continue

                if soi != -1:
                    frame_buf = bytearray(payload[soi:])
                    in_frame = True
                elif in_frame:
                    frame_buf.extend(payload)

                if in_frame:
                    eoi = frame_buf.rfind(b"\xff\xd9")
                    if eoi != -1:
                        jpeg_bytes = bytes(frame_buf[: eoi + 2])
                        frame_buf.clear()
                        in_frame = False
                        if len(jpeg_bytes) > 500:
                            with self.video_cond:
                                self.latest_jpeg_frame = jpeg_bytes
                                self.frame_seq += 1
                                self.last_video_time = time.time()
                                self.video_cond.notify_all()
                    elif len(frame_buf) > 350000:
                        frame_buf.clear()
                        in_frame = False
            except socket.timeout:
                continue
            except Exception:
                time.sleep(0.05)

    def _load_trim(self):
        try:
            if os.path.exists(TRIM_FILE):
                with open(TRIM_FILE, "r") as f:
                    d = json.load(f)
                self.trim_roll = max(-20, min(20, int(d.get("roll", 0))))
                self.trim_pitch = max(-20, min(20, int(d.get("pitch", 0))))
                self.trim_throttle = max(-20, min(20, int(d.get("throttle", 0))))
                self.trim_yaw = max(-20, min(20, int(d.get("yaw", 0))))
        except Exception:
            pass

    def _load_flight_state(self):
        try:
            if not os.path.exists(FLIGHT_STATE_FILE):
                return
            with open(FLIGHT_STATE_FILE, "r") as f:
                data = json.load(f)
            state = str(data.get("state", STATE_DISARMED)).upper()
            self.last_land_time = float(data.get("last_land_time", 0.0) or 0.0)
            if state in (STATE_FLYING, STATE_SAFE_LAND):
                self.flight_state = STATE_UNKNOWN
                self.is_flying = True
                self.current_packet = self.packet_resting
                print("🛸 [KaiDrone] ⚠️ State pemulihan tidak pasti: UNKNOWN (is_flying=True). Gunakan LAND untuk turun aman.")
            elif state == STATE_LANDED:
                self.flight_state = STATE_LANDED
                self.is_flying = False
                self.current_packet = self.packet_resting
            else:
                self.flight_state = STATE_DISARMED
                self.is_flying = False
        except Exception:
            self.flight_state = STATE_DISARMED
            self.is_flying = False

    def _save_flight_state(self):
        try:
            data = {
                "state": self.flight_state,
                "is_flying": bool(self.is_flying),
                "last_land_time": float(self.last_land_time)
            }
            tmp = FLIGHT_STATE_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, FLIGHT_STATE_FILE)
        except Exception:
            pass

    def _set_flight_state(self, state, is_flying=None):
        self.flight_state = state
        if is_flying is None:
            self.is_flying = state in (STATE_FLYING, STATE_SAFE_LAND, STATE_UNKNOWN)
        else:
            self.is_flying = bool(is_flying)
        self._save_flight_state()

    def _safe_land_throttle(self, delta):
        return max(1, min(255, 128 + self.trim_throttle + int(delta)))

    def _safe_land_packet(self, delta, flags=0x00):
        return self._calc_dynamic_packet(
            128 + self.trim_roll,
            128 + self.trim_pitch,
            self._safe_land_throttle(delta),
            128 + self.trim_yaw,
            flags
        )

    def _stop_packet(self):
        return self._calc_dynamic_packet(128, 128, 128, 128, 0x02)

    def _hold_stop(self):
        with self.lock:
            if self.action_reset_timer:
                self.action_reset_timer.cancel()
                self.action_reset_timer = None
            self.current_packet = self._stop_packet()
        self.last_land_time = time.time()
        self.last_toggle_time = time.time()
        self.climb_events = []
        self._set_flight_state(STATE_LANDED, False)
        print("🛸 [KaiDrone] 🛑 MOTOR STOP (0x02) DITAHAN · state=LANDED")

    def _stop_safe_land_thread(self):
        event = self.safe_land_stop_event
        if event is not None:
            event.set()
        thread = self.safe_land_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self.safe_land_thread = None
        self.safe_land_stop_event = None
        self.safe_land_confirm_event = None

    def _start_safe_land(self, reason="land"):
        self._stop_safe_land_thread()
        with self.lock:
            if self.action_reset_timer:
                self.action_reset_timer.cancel()
                self.action_reset_timer = None
            self.current_packet = self._safe_land_packet(SAFE_LAND_DESCENT_DELTA)
        self.safe_land_paused = False
        self.climb_events = []
        stop_event = threading.Event()
        confirm_event = threading.Event()
        self.safe_land_stop_event = stop_event
        self.safe_land_confirm_event = confirm_event
        self._set_flight_state(STATE_SAFE_LAND, True)
        self.safe_land_thread = threading.Thread(
            target=self._safe_land_worker,
            args=(stop_event, confirm_event),
            daemon=True
        )
        self.safe_land_thread.start()
        print(f"🛸 [KaiDrone] 🪂 SAFE LAND ({reason}): turun pelan, gas={self._safe_land_throttle(SAFE_LAND_DESCENT_DELTA)}")
        return {"success": True, "action": "safe_land_started"}

    def _safe_land_worker(self, stop_event, confirm_event):
        started_at = time.time()
        settle_started = None
        while self.running and not stop_event.is_set():
            if confirm_event.is_set():
                break
            elapsed = time.time() - started_at
            if self.safe_land_paused:
                packet = self._safe_land_packet(SAFE_LAND_PAUSE_DELTA)
            elif elapsed < SAFE_LAND_MAX_SECONDS:
                packet = self._safe_land_packet(SAFE_LAND_DESCENT_DELTA)
            else:
                if settle_started is None:
                    settle_started = time.time()
                    print("🛸 [KaiDrone] 🪂 Batas turun tercapai: hover rendah, siap sentuh.")
                if time.time() - settle_started >= SAFE_LAND_SETTLE_SECONDS:
                    break
                packet = self._safe_land_packet(SAFE_LAND_SETTLE_DELTA)
            with self.lock:
                self.current_packet = packet
            time.sleep(0.04)
        if stop_event.is_set() and not confirm_event.is_set():
            return
        self._hold_stop()

    def _confirm_safe_land(self):
        event = self.safe_land_confirm_event
        if event is not None:
            event.set()
            self.safe_land_paused = False
            return True
        self._hold_stop()
        return False

    def _pause_safe_land(self, paused=True):
        if self.flight_state != STATE_SAFE_LAND:
            return False
        self.safe_land_paused = bool(paused)
        if self.safe_land_paused:
            with self.lock:
                self.current_packet = self._safe_land_packet(SAFE_LAND_PAUSE_DELTA)
            print("🛸 [KaiDrone] ⏸️ Safe land dijeda (hover rendah). LAND lagi untuk lanjut, LAND saat turun untuk konfirmasi mendarat.")
        else:
            print("🛸 [KaiDrone] ▶️ Safe land dilanjutkan.")
        return True

    def _clear_climb_window(self):
        self.climb_events = []

    def _climb_allowed(self):
        now = time.time()
        self.climb_events = [t for t in self.climb_events if now - t < CLIMB_LIMIT_WINDOW]
        if len(self.climb_events) >= CLIMB_LIMIT_COUNT:
            return False
        self.climb_events.append(now)
        return True

    def set_trim(self, roll_delta=0, pitch_delta=0, throttle_delta=0, yaw_delta=0, reset=False):
        with self.lock:
            if reset:
                self.trim_roll = 0
                self.trim_pitch = 0
                self.trim_throttle = 0
                self.trim_yaw = 0
            else:
                self.trim_roll = max(-20, min(20, self.trim_roll + int(roll_delta)))
                self.trim_pitch = max(-20, min(20, self.trim_pitch + int(pitch_delta)))
                self.trim_throttle = max(-20, min(20, self.trim_throttle + int(throttle_delta)))
                self.trim_yaw = max(-20, min(20, self.trim_yaw + int(yaw_delta)))
            self.packet_resting = self._calc_dynamic_packet(
                128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw, 0x00
            )
            if self.action_reset_timer is None and self.flight_state not in (STATE_SAFE_LAND, STATE_LANDED):
                self.current_packet = self.packet_resting
        try:
            with open(TRIM_FILE, "w") as f:
                json.dump({"roll": self.trim_roll, "pitch": self.trim_pitch, "throttle": self.trim_throttle, "yaw": self.trim_yaw}, f)
        except Exception:
            pass
        print(f"⚖️ [KaiDrone Trim] Roll={self.trim_roll:+d}, Pitch={self.trim_pitch:+d}, Gas={self.trim_throttle:+d}, Yaw={self.trim_yaw:+d}")
        return {"roll": self.trim_roll, "pitch": self.trim_pitch, "throttle": self.trim_throttle, "yaw": self.trim_yaw}

    def get_status(self):
        now = time.time()
        has_video = (self.latest_jpeg_frame is not None) and ((now - self.last_video_time) < 3.0)
        connected = bool(self.last_reported_ip and self.last_reported_ip.startswith("192.168.80."))
        climb_limited = len([t for t in self.climb_events if now - t < CLIMB_LIMIT_WINDOW]) >= CLIMB_LIMIT_COUNT
        return {
            "connected": connected,
            "isFlying": self.is_flying,
            "state": self.flight_state,
            "safeLand": self.flight_state == STATE_SAFE_LAND,
            "safeLandPaused": self.safe_land_paused,
            "lastLandTime": self.last_land_time,
            "climbLimited": climb_limited,
            "hasVideo": has_video,
            "frameSeq": self.frame_seq,
            "battery": self.battery_level,
            "trim": {"roll": self.trim_roll, "pitch": self.trim_pitch, "throttle": self.trim_throttle, "yaw": self.trim_yaw}
        }

    def _calc_dynamic_packet(self, r, p, t, y, f1=0x00, f2=0x00):
        """Generates authentic 20-byte flight packet matching KAI FPV 66 14 ... 99 structure."""
        r_b = max(1, min(255, int(r))) & 0xFF
        p_b = max(1, min(255, int(p))) & 0xFF
        t_b = max(1, min(255, int(t))) & 0xFF
        y_b = max(1, min(255, int(y))) & 0xFF
        f1_b = int(f1) & 0xFF
        f2_b = int(f2) & 0xFF
        chk = (r_b ^ p_b ^ t_b ^ y_b ^ f1_b ^ f2_b) & 0xFF

        pkt = bytearray(20)
        pkt[0] = 0x66
        pkt[1] = 0x14
        pkt[2] = r_b
        pkt[3] = p_b
        pkt[4] = t_b
        pkt[5] = y_b
        pkt[6] = f1_b
        pkt[7] = f2_b
        # bytes 8 to 17 are 0x00
        pkt[18] = chk
        pkt[19] = 0x99
        return bytes(pkt)

    def _stream_loop(self):
        """Continuous 25 Hz loop streaming heartbeats and flight packets to UDP port 3456."""
        counter = 0
        while self.running:
            try:
                counter += 1
                with self.lock:
                    pkt = self.current_packet

                # 1. Primary flight packet to port 3456 (unicast only to prevent duplicate packet jitter)
                self.sock.sendto(pkt, (DRONE_IP, UDP_PORT))

                # 2. Heartbeat packet (every 10 cycles = ~400ms)
                if counter % 10 == 0:
                    self.sock.sendto(self.packet_heartbeat, (DRONE_IP, UDP_PORT))

                time.sleep(0.04) # 25 Hz
            except Exception:
                time.sleep(0.05)

    def execute_command(self, cmd_str, force=False):
        cmd = cmd_str.strip().lower()
        print(f"🛸 [KaiDrone] Executing flight command: \"{cmd}\"")

        if self.action_reset_timer:
            self.action_reset_timer.cancel()
            self.action_reset_timer = None

        if cmd == "calibrate":
            if self.flight_state in (STATE_FLYING, STATE_SAFE_LAND, STATE_UNKNOWN):
                print("🛸 [KaiDrone] 🛡️ Calibrate ditolak: drone belum aman di tanah.")
                return {"success": False, "error": "calibrate_requires_landed"}
            with self.lock:
                self.current_packet = self._calc_dynamic_packet(128, 128, 128, 128, 0x04)
            print("🛸 [KaiDrone] Gyro Calibration (0x04) Sent!")

            def _finish_cal():
                with self.lock:
                    self.current_packet = self._stop_packet() if self.flight_state == STATE_LANDED else self.packet_resting
                print("🛸 [KaiDrone] Gyroscope Calibration Complete.")

            threading.Timer(0.8, _finish_cal).start()
            return {"success": True, "action": "calibrate"}

        elif cmd == "takeoff":
            if self.flight_state == STATE_FLYING:
                print("🛸 [KaiDrone] 🛡️ Takeoff ignored: sudah terbang.")
                return {"success": True, "action": "already_flying", "ignored": True}
            if self.flight_state == STATE_SAFE_LAND:
                print("🛸 [KaiDrone] 🛡️ Takeoff ditolak: safe land sedang aktif.")
                return {"success": False, "error": "safe_land_active"}
            if self.flight_state == STATE_UNKNOWN:
                print("🛸 [KaiDrone] 🛡️ Takeoff ditolak: state tidak pasti. Gunakan LAND untuk turun aman.")
                return {"success": False, "error": "state_unknown_use_land"}
            if self.flight_state not in (STATE_DISARMED, STATE_LANDED):
                return {"success": False, "error": "takeoff_blocked"}
            now = time.time()
            if now - self.last_toggle_time < 2.2:
                print("🛸 [KaiDrone] 🛡️ Anti-Bounce: Mengabaikan takeoff terlalu cepat (< 2.2s).")
                return {"success": True, "action": "debounced"}
            self.last_toggle_time = now
            with self.lock:
                self.current_packet = self.packet_takeoff
            self._clear_climb_window()
            self._set_flight_state(STATE_FLYING, True)
            print("🛸 [KaiDrone] 🚀 ENGINES ENGAGED: TAKEOFF PULSE (0.45s) TRANSMITTED!")

            def _steady_hover():
                with self.lock:
                    if self.flight_state == STATE_FLYING:
                        self.current_packet = self.packet_resting
                print("🛸 [KaiDrone] Hovering steady in mid-air (25Hz neutral stream active).")

            self.action_reset_timer = threading.Timer(0.45, _steady_hover)
            self.action_reset_timer.start()
            return {"success": True, "action": "takeoff"}

        elif cmd == "land":
            if self.flight_state == STATE_SAFE_LAND:
                if self.safe_land_paused:
                    self._pause_safe_land(False)
                    return {"success": True, "action": "safe_land_resumed"}
                self._confirm_safe_land()
                return {"success": True, "action": "land"}
            if self.flight_state in (STATE_DISARMED, STATE_LANDED):
                if force:
                    return self._start_safe_land("land_force")
                print("🛸 [KaiDrone] 🛡️ Land ignored: drone sudah di tanah. Tidak ada toggle 0x01.")
                return {"success": True, "action": "already_landed", "ignored": True}
            return self._start_safe_land("land")

        elif cmd in ("stop", "emergency", "soft_land"):
            if self.flight_state == STATE_LANDED:
                self._hold_stop()
                return {"success": True, "action": "land"}
            if self.flight_state == STATE_SAFE_LAND:
                if self.safe_land_paused:
                    self._pause_safe_land(False)
                    return {"success": True, "action": "safe_land_resumed"}
                return {"success": True, "action": "safe_land_active"}
            if self.flight_state == STATE_DISARMED:
                self._hold_stop()
                return {"success": True, "action": "land"}
            return self._start_safe_land("soft_land")

        elif cmd == "kill":
            if self.flight_state not in (STATE_LANDED, STATE_DISARMED) and not force:
                print("🛸 [KaiDrone] 🛡️ Kill ditolak saat terbang tanpa force=true.")
                return {"success": False, "error": "kill_requires_force"}
            self._stop_safe_land_thread()
            self.last_toggle_time = time.time()
            self._hold_stop()
            print("🛸 [KaiDrone] 🛑 HARD MOTOR KILL (0x02) TRANSMITTED!")
            return {"success": True, "action": "hard_kill"}

        elif cmd == "hover":
            if self.flight_state == STATE_SAFE_LAND:
                self._pause_safe_land(True)
                return {"success": True, "action": "safe_land_paused"}
            if self.flight_state == STATE_LANDED:
                self._hold_stop()
                return {"success": True, "action": "already_landed", "ignored": True}
            self._clear_climb_window()
            self._reset_to_hover()
            return {"success": True, "action": "hover"}

        elif cmd.startswith(("left", "right", "forward", "back", "up", "down", "cw", "ccw")):
            if self.flight_state == STATE_SAFE_LAND:
                print("🛸 [KaiDrone] 🛡️ Perintah gerak ditolak: safe land sedang aktif.")
                return {"success": True, "action": "safe_land_active", "ignored": True}
            if self.flight_state != STATE_FLYING:
                print("🛸 [KaiDrone] 🛡️ Perintah gerak ditolak: drone belum terbang.")
                return {"success": True, "action": "not_flying", "ignored": True}
            if cmd.startswith("up"):
                if not self._climb_allowed():
                    print("🛸 [KaiDrone] 🛡️ Climb dibatasi sementara (climb_limited).")
                    return {"success": True, "action": "climb_limited", "ignored": True}
            elif cmd.startswith("down"):
                self._clear_climb_window()

            if cmd.startswith("left"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll - INDOOR_TILT, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw,
                    128 + self.trim_roll + BRAKE_TILT, 128 + self.trim_pitch, "strafe_left"
                )
            elif cmd.startswith("right"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll + INDOOR_TILT, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw,
                    128 + self.trim_roll - BRAKE_TILT, 128 + self.trim_pitch, "strafe_right"
                )
            elif cmd.startswith("forward"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch + INDOOR_TILT, 128 + self.trim_throttle, 128 + self.trim_yaw,
                    None, None, "forward"
                )
            elif cmd.startswith("back"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch - INDOOR_TILT, 128 + self.trim_throttle, 128 + self.trim_yaw,
                    None, None, "reverse"
                )
            elif cmd.startswith("up"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle + INDOOR_THROTTLE, 128 + self.trim_yaw,
                    None, None, "climb"
                )
            elif cmd.startswith("down"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle - INDOOR_THROTTLE, 128 + self.trim_yaw,
                    None, None, "descend"
                )
            elif cmd.startswith("cw"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw + INDOOR_TILT,
                    None, None, "yaw_cw"
                )
            elif cmd.startswith("ccw"):
                return self._execute_braked_maneuver(
                    128 + self.trim_roll, 128 + self.trim_pitch, 128 + self.trim_throttle, 128 + self.trim_yaw - INDOOR_TILT,
                    None, None, "yaw_ccw"
                )

        else:
            self._reset_to_hover()
            return {"success": True, "action": "hover"}

    def _execute_braked_maneuver(self, r, p, t, y, brake_r, brake_p, action_name):
        """Runs a gentle indoor maneuver followed by an active counter-brake pulse."""
        with self.lock:
            self.current_packet = self._calc_dynamic_packet(r, p, t, y, 0x00)

        def _apply_brake():
            if self.flight_state != STATE_FLYING:
                return
            if BRAKE_DURATION > 0 and brake_r is not None and brake_p is not None:
                with self.lock:
                    self.current_packet = self._calc_dynamic_packet(brake_r, brake_p, 128 + self.trim_throttle, 128 + self.trim_yaw, 0x00)
                self.action_reset_timer = threading.Timer(BRAKE_DURATION, self._reset_to_hover)
                self.action_reset_timer.start()
            else:
                self._reset_to_hover()

        self.action_reset_timer = threading.Timer(MANEUVER_DURATION, _apply_brake)
        self.action_reset_timer.start()
        return {"success": True, "action": action_name}

    def _reset_to_hover(self):
        with self.lock:
            self.action_reset_timer = None
            if self.flight_state in (STATE_SAFE_LAND, STATE_LANDED):
                return
            self.current_packet = self.packet_resting
        print("🛸 [KaiDrone] Sticks centered (Stable Hover).")
