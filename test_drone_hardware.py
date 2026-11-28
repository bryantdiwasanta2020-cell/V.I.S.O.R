#!/usr/bin/env python3
"""
KAI FPV DIRECT HARDWARE TEST & DIAGNOSTIC SUITE
=============================================
Runs locally on MacBook while connected to 'Kai Fpv 0769cfbd'.
Auto-detects drone IP, sends arming & takeoff test pulses, and logs results.
"""

import socket
import time
import subprocess
import os

LOG_FILE = "/Users/macbook/Documents/AI/visor/drone_test.log"

def log(msg):
    ts = time.strftime("%H:%M:%S")
    entry = f"[{ts}] {msg}"
    print(entry)
    with open(LOG_FILE, "a") as f:
        f.write(entry + "\n")

def get_current_wifi():
    try:
        res = subprocess.run(["/System/Library/PrivateFrameworks/Apple80211.framework/Resources/airport", "-I"],
                             capture_output=True, text=True, timeout=2)
        for line in res.stdout.splitlines():
            if " SSID: " in line:
                return line.split(" SSID: ")[1].strip()
    except Exception:
        pass
    return "UNKNOWN"

def get_gateway():
    try:
        res = subprocess.run(["netstat", "-nr"], capture_output=True, text=True, timeout=2)
        for line in res.stdout.splitlines():
            if line.startswith("default") and "en0" in line:
                parts = line.split()
                if len(parts) >= 2:
                    return parts[1]
    except Exception:
        pass
    return None

def calc_chk_21(payload):
    chk = 0
    for b in payload:
        chk ^= b
    return chk & 0xFF

def calc_chk_8(payload):
    chk = 0
    for b in payload[1:6]:
        chk ^= b
    return chk & 0xFF

def main():
    with open(LOG_FILE, "w") as f:
        f.write("=== KAI FPV HARDWARE DIAGNOSTIC LOG ===\n")

    ssid = get_current_wifi()
    gw = get_gateway()
    log(f"Current Wi-Fi SSID: {ssid}")
    log(f"Current Gateway IP: {gw}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    target_ips = []
    if gw and gw.count(".") == 3:
        target_ips.append(gw)
    for default_ip in ["192.168.1.1", "192.168.4.1", "192.168.0.1", "172.16.10.1", "255.255.255.255"]:
        if default_ip not in target_ips:
            target_ips.append(default_ip)

    target_ports = [7099, 8800, 7070, 8888]
    log(f"Target IPs: {target_ips}")
    log(f"Target Ports: {target_ports}")

    # Step 1: Send Heartbeat / Unlock Motors (Arming) for 2 seconds
    log("Step 1: Sending Motor Arming / Unlock Sequence (2.0s)...")
    start = time.time()
    while time.time() - start < 2.0:
        # Arm packet with cmd = 0x08 and throttle = 0 (unlock idle)
        p21 = bytearray([
            0x03, 0x66, 0x14,
            128, 128, 0, 128, # roll, pitch, throttle=0, yaw
            0x08, 0x01,       # cmd=0x08 (Arm), speed=1
            0,0,0,0,0,0,0,0,0,0
        ])
        p21.append(calc_chk_21(p21))
        p21.append(0x99)

        for ip in target_ips:
            for port in target_ports:
                try:
                    sock.sendto(p21, (ip, port))
                except Exception:
                    pass
        time.sleep(0.04)

    # Step 2: Send One-Key Takeoff Pulse for 2.0 seconds
    log("Step 2: Sending ONE-KEY TAKEOFF Pulse (cmd = 0x01, throttle = 180)...")
    start = time.time()
    while time.time() - start < 2.5:
        p21 = bytearray([
            0x03, 0x66, 0x14,
            128, 128, 180, 128, # roll, pitch, throttle=180, yaw
            0x01, 0x01,         # cmd=0x01 (Takeoff), speed=1
            0,0,0,0,0,0,0,0,0,0
        ])
        p21.append(calc_chk_21(p21))
        p21.append(0x99)

        # Also send 8-byte Syma Takeoff
        p8 = bytearray([0x66, 128, 128, 180, 128, 0x01])
        p8.append(calc_chk_8(p8))
        p8.append(0x99)

        for ip in target_ips:
            for port in target_ports:
                try:
                    sock.sendto(p21, (ip, port))
                    if port in [7070, 8800]:
                        sock.sendto(p8, (ip, port))
                except Exception:
                    pass
        time.sleep(0.04)

    log("Step 3: Test completed. Check if drone motors reacted or spun!")

if __name__ == "__main__":
    main()
