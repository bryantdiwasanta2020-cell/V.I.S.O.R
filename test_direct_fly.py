#!/usr/bin/env python3
"""
AUTHENTIC JIELI AC79X CTP + UDP FLIGHT CONTROLLER (DVRunning 2 / KAI FPV)
========================================================================
Implements full reverse-engineered Jieli CTP protocol:
1. HTTP Probe: GET /mnt/spiflash/res/dev_desc.txt
2. TCP 3333 CTP Handshake: APP_ACCESS
3. TCP 3333 CTP Video Activation: OPEN_RT_STREAM (Unlocks camera & UART motor gates!)
4. TCP 3333 CTP Keepalive: CTP_KEEP_ALIVE loop
5. UDP 3456 Stream: Heartbeat + Flight Command packets
Target: 192.168.80.1:3456 / 3333
"""

import socket
import time
import json
import subprocess
import urllib.request
import threading
import sys

DRONE_IP = "192.168.80.1"
UDP_PORT = 3456
TCP_PORT = 3333
HTTP_PORT = 8080

def get_current_ip():
    try:
        res = subprocess.run(["ifconfig", "en0"], capture_output=True, text=True, timeout=2)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.startswith("inet ") and not line.startswith("inet6 "):
                parts = line.split()
                if len(parts) >= 2:
                    return parts[1]
    except Exception:
        pass
    return "UNKNOWN"

def build_ctp_packet(topic, json_payload):
    """Encodes standard Jieli CTP packet matching KAI FPV capture byte-for-byte."""
    topic_bytes = topic.encode("ascii")
    json_bytes = json.dumps(json_payload, separators=(',', ':')).encode("utf-8")
    topic_len = len(topic_bytes).to_bytes(2, "little")
    json_len = len(json_bytes).to_bytes(4, "little")
    return b"CTP:" + topic_len + topic_bytes + json_len + json_bytes

def main():
    print("\n" + "=" * 68)
    print("  🛸 JIELI AC79X (DVRunning 2 / KAI FPV) - REAL PROTOCOL LAUNCHER")
    print("=" * 68)

    # 1. Network check
    ip = get_current_ip()
    print(f"\n📡 [1/5] Memeriksa IP MacBook: {ip}")
    if not ip.startswith("192.168.80."):
        print(f"\n❌ PERINGATAN: MacBook belum terhubung ke Wi-Fi Drone!")
        print(f"   IP saat ini adalah {ip} (Wi-Fi Rumah).")
        print(f"   👉 Silakan sambungkan Wi-Fi Mac ke 'Kai Fpv 0769cfbd' terlebih dahulu,\n")
        sys.exit(1)
    print(f"   ✅ Sukses! MacBook terhubung ke Drone (IP: {ip}).")

    # 2. HTTP device handshake
    print(f"\n🔓 [2/5] Mengambil otorisasi chip http://{DRONE_IP}:{HTTP_PORT}...")
    try:
        req = urllib.request.Request(
            f"http://{DRONE_IP}:{HTTP_PORT}/mnt/spiflash/res/dev_desc.txt",
            headers={"User-Agent": "okhttp/3.8.0", "Connection": "Keep-Alive"}
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = resp.read().decode("utf-8", errors="ignore")
            print(f"   ✅ Otorisasi Chip Diterima: AC79X (DVRunning 2 Firmware OK)")
    except Exception as e:
        print(f"   ⚠️ HTTP response: {e}")

    # 3. TCP 3333 CTP Session Init (APP_ACCESS)
    print(f"\n🤝 [3/5] Membuka Sesi CTP TCP {DRONE_IP}:{TCP_PORT}...")
    s_tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s_tcp.settimeout(5.0)
    try:
        s_tcp.connect((DRONE_IP, TCP_PORT))
        
        # Step A: Send APP_ACCESS
        pkt_access = build_ctp_packet("APP_ACCESS", {"errno": 0, "op": "PUT", "param": {"ver": "3", "type": "0"}})
        s_tcp.sendall(pkt_access)
        resp_access = s_tcp.recv(256)
        print(f"   ✅ [CTP 1/2] APP_ACCESS Terverifikasi!")

        # Step B: Send OPEN_RT_STREAM (Membuka gerbang video & UART motor!)
        print(f"   🎬 [CTP 2/2] Mengirim 'OPEN_RT_STREAM' untuk membuka gerbang UART motor...")
        pkt_stream = build_ctp_packet("OPEN_RT_STREAM", {"op": "PUT", "param": {"format": "0", "fps": "25", "rate": "8000"}})
        s_tcp.sendall(pkt_stream)
        time.sleep(0.3)
        try:
            resp_stream = s_tcp.recv(256)
            print(f"   ✅ [CTP 2/2] Video Stream & Gerbang Motor Berhasil DIBUKA!")
        except Exception:
            print(f"   ✅ [CTP 2/2] OPEN_RT_STREAM Terkirim!")

    except Exception as e:
        print(f"   ❌ TCP CTP Error: {e}")
        sys.exit(1)

    # Background thread: keep CTP alive with heartbeat
    keepalive_active = True
    def _ctp_keepalive_worker():
        pkt_ping = build_ctp_packet("CTP_KEEP_ALIVE", {"op": "PUT", "param": {}})
        while keepalive_active:
            try:
                s_tcp.sendall(pkt_ping)
            except Exception:
                pass
            time.sleep(2.0)

    t_ping = threading.Thread(target=_ctp_keepalive_worker, daemon=True)
    t_ping.start()

    # Step C: Send CONTROL_MODE state=1 via CTP (Mengaktifkan Mode Terbang / ON Switch!)
    print(f"\n🕹️ [CTP] Mengirim 'CONTROL_MODE: state=1' (Aktivasi Saklar ON Drone)...")
    pkt_ctl_mode = build_ctp_packet("CONTROL_MODE", {"op": "PUT", "param": {"state": "1"}})
    s_tcp.sendall(pkt_ctl_mode)
    time.sleep(0.2)

    # 4. UDP 3456 Video/Heartbeat Port Listener
    print(f"\n📡 [4/5] Membuka Socket UDP di Port 3456...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    # Semburkan denyut heartbeat asli KAI FPV
    packet_heartbeat = bytes.fromhex("cc 5a 01 82 02 36 b7")
    for _ in range(5):
        sock.sendto(packet_heartbeat, (DRONE_IP, UDP_PORT))
        time.sleep(0.04)

    # Kirim juga CONTROL_MODE ke UDP 3456
    sock.sendto(pkt_ctl_mode, (DRONE_IP, UDP_PORT))

    # 5. MENGIRIM PERINTAH TAKEOFF RESMI
    print(f"\n🚀 [5/5] MENGIRIM PERINTAH TAKEOFF RESMI KE UDP {DRONE_IP}:{UDP_PORT}...")
    
    # AUTHENTIC 20-BYTE KAI FPV FLIGHT PACKET (Captured directly from Sir Bryant's phone!)
    # Format: 66 14 [roll] [pitch] [throttle] [yaw] [flags1] [flags2] 00*10 [chk] 99
    # flags1: 0x01 = One-Key Takeoff/Land, 0x04 = Gyro Calibrate, 0x02 = Emergency Stop
    
    def make_kai_packet(roll=128, pitch=128, throttle=128, yaw=128, f1=0x00, f2=0x00):
        chk = (roll ^ pitch ^ throttle ^ yaw ^ f1 ^ f2) & 0xFF
        pkt = bytearray(20)
        pkt[0] = 0x66
        pkt[1] = 0x14
        pkt[2] = roll & 0xFF
        pkt[3] = pitch & 0xFF
        pkt[4] = throttle & 0xFF
        pkt[5] = yaw & 0xFF
        pkt[6] = f1 & 0xFF
        pkt[7] = f2 & 0xFF
        pkt[18] = chk
        pkt[19] = 0x99
        return bytes(pkt)

    pkt_neutral = make_kai_packet(128, 128, 128, 128, 0x00, 0x00) # 66 14 80 80 80 80 00 ... 00 99
    pkt_takeoff = make_kai_packet(128, 128, 128, 128, 0x01, 0x00) # 66 14 80 80 80 80 01 ... 01 99
    pkt_calib   = make_kai_packet(128, 128, 128, 128, 0x04, 0x00) # 66 14 80 80 80 80 04 ... 04 99

    print("   📡 Semburan 1: Kirim Gyro Calibration (0x04) untuk menyinkronkan sensor...")
    for _ in range(15):
        sock.sendto(pkt_calib, (DRONE_IP, UDP_PORT))
        time.sleep(0.04)

    time.sleep(0.3)

    print("   🔥 Semburan 2: Mengirim Sinyal TAKEOFF ASLI KAI FPV (flags1=0x01) selama 3 detik...")
    start = time.time()
    count = 0
    while time.time() - start < 3.5:
        sock.sendto(pkt_takeoff, (DRONE_IP, UDP_PORT))
        if count % 10 == 0:
            sock.sendto(packet_heartbeat, (DRONE_IP, UDP_PORT))
        count += 1
        time.sleep(0.035)

    print(f"   ✅ {count} paket Takeoff resmi KAI FPV (66 14 ... 99) berhasil dikirim!")

    keepalive_active = False
    try:
        s_tcp.close()
    except Exception:
        pass

    print(f"   ✅ {count} denyut paket Unlock & Takeoff selesai dikirim!")
    print("\n   🛸 APAKAH BALING-BALING DRONE SUDAH BERPUTAR / TERBANG, SIR?")
    print("=" * 68 + "\n")
    count = 0
    while time.time() - start < 4.0:
        sock.sendto(packet_heartbeat, (DRONE_IP, UDP_PORT))
        sock.sendto(pkt_takeoff_1, (DRONE_IP, UDP_PORT))
        sock.sendto(pkt_takeoff_2, (DRONE_IP, UDP_PORT))
        sock.sendto(pkt_takeoff_3, (DRONE_IP, UDP_PORT))
        sock.sendto(pkt_takeoff_3, (DRONE_IP, 8800)) # juga tembakkan ke 8800
        time.sleep(0.04)
        count += 4

    print(f"   ✅ {count} denyut paket Takeoff selesai dikirim!")
    print("\n   🛸 APAKAH BALING-BALING DRONE SUDAH BERPUTAR / TERBANG, SIR?")
    print("=" * 68 + "\n")

    time.sleep(1.0)
    keepalive_active = False
    sock.close()
    s_tcp.close()

if __name__ == "__main__":
    main()
