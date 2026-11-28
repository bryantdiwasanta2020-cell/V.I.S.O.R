#!/usr/bin/env python3
import socket, json, time

DRONE_IP = "192.168.80.1"
def build_ctp(topic, payload):
    tb = topic.encode("ascii")
    jb = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return b"CTP:" + len(tb).to_bytes(2, "little") + tb + len(jb).to_bytes(4, "little") + jb

vsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
vsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
vsock.bind(("", 2224))
vsock.settimeout(3.0)

tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
tcp.settimeout(3.0)
tcp.connect((DRONE_IP, 3333))
tcp.sendall(build_ctp("APP_ACCESS", {"errno": 0, "op": "PUT", "param": {"ver": "3", "type": "0"}}))
time.sleep(0.2)
try: tcp.recv(4096)
except Exception: pass
tcp.sendall(build_ctp("OPEN_RT_STREAM", {"op": "PUT", "param": {"format": "0", "w": "640", "h": "480", "fps": "25", "rate": "0"}}))

print("📷 Inspecting first 6 UDP 2224 packets:")
for i in range(6):
    try:
        pkt, addr = vsock.recvfrom(65535)
        soi = pkt.find(b"\xff\xd8")
        eoi = pkt.find(b"\xff\xd9")
        print(f"\n[Pkt #{i+1}] len={len(pkt)} | SOI={soi} | EOI={eoi}")
        print(f"  hdr[0:20] : {pkt[:20].hex(' ')}")
        print(f"  hdr[20:44]: {pkt[20:44].hex(' ')}")
    except Exception as e:
        print("Timeout/err:", e)
        break

tcp.close()
vsock.close()
