#!/usr/bin/env python3
"""
JIELI AC79X (KAI FPV / K100 MAX PRO) - VIDEO STREAM PROBE V2
============================================================
Reads full CTP responses for APP_ACCESS, DATE_TIME, OPEN_RT_STREAM
and probes Jieli video ports (2224, 2228, 2229, 6666, 8888, etc.).
"""

import socket
import json
import time
import threading

DRONE_IP = "192.168.80.1"
TCP_PORT = 3333

def build_ctp(topic, payload):
    tb = topic.encode("ascii")
    jb = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return b"CTP:" + len(tb).to_bytes(2, "little") + tb + len(jb).to_bytes(4, "little") + jb

def listen_udp(port, results):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", port))
        s.settimeout(4.0)
        while True:
            data, addr = s.recvfrom(65535)
            # Ignore local broadcast echo from 192.168.80.2
            if addr[0] == DRONE_IP:
                results[f"UDP:{port}"] = (len(data), data[:20].hex(" "))
                break
        s.close()
    except Exception:
        pass

def read_all_ctp(tcp, wait=0.4):
    tcp.settimeout(wait)
    chunks = []
    while True:
        try:
            d = tcp.recv(4096)
            if not d:
                break
            chunks.append(d)
        except Exception:
            break
    return b"".join(chunks)

def main():
    print("\n" + "=" * 65)
    print("  📷 JIELI AC79X DRONE CAMERA STREAM PROBE V2")
    print("=" * 65)

    results = {}
    udp_ports = [2224, 2225, 2228, 2229, 6666, 8888, 9999, 5000, 7070, 8000, 1234]
    threads = []
    for p in udp_ports:
        t = threading.Thread(target=listen_udp, args=(p, results), daemon=True)
        t.start()
        threads.append(t)

    try:
        tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp.settimeout(3.0)
        tcp.connect((DRONE_IP, TCP_PORT))

        # 1. APP_ACCESS
        tcp.sendall(build_ctp("APP_ACCESS", {"errno": 0, "op": "PUT", "param": {"ver": "3", "type": "0"}}))
        print("🤝 APP_ACCESS:\n  ", read_all_ctp(tcp, 0.5))

        # 2. DATE_TIME
        now_str = time.strftime("%Y%m%d%H%M%S")
        tcp.sendall(build_ctp("DATE_TIME", {"op": "PUT", "param": {"date": now_str}}))
        dt_resp = read_all_ctp(tcp, 0.3)
        if dt_resp:
            print("🕒 DATE_TIME:\n  ", dt_resp)

        # 3. OPEN_RT_STREAM (format=0 JPEG, format=1 H264 fallback)
        tcp.sendall(build_ctp("OPEN_RT_STREAM", {"op": "PUT", "param": {"format": "0", "w": "640", "h": "360", "fps": "25"}}))
        rt_resp = read_all_ctp(tcp, 0.6)
        print("🎬 OPEN_RT_STREAM (JPEG):\n  ", rt_resp)

        if not results:
            tcp.sendall(build_ctp("OPEN_RT_STREAM", {"op": "PUT", "param": {"format": "1", "w": "640", "h": "360", "fps": "25"}}))
            rt_resp2 = read_all_ctp(tcp, 0.6)
            if rt_resp2:
                print("🎬 OPEN_RT_STREAM (H264):\n  ", rt_resp2)

    except Exception as e:
        print(f"❌ Gagal koneksi TCP 3333: {e}")
        return

    print("⏳ Menunggu paket video langsung dari IP Drone (192.168.80.1)...")
    for t in threads:
        t.join(timeout=4.2)

    try:
        tcp.close()
    except Exception:
        pass

    print("\n📊 HASIL DETEKSI VIDEO STREAM:")
    if results:
        for k, v in results.items():
            print(f"   ✅ {k} -> {v}")
    else:
        print("   ⚠️ Belum ada paket UDP dari 192.168.80.1 di port standar.")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    main()
