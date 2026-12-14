import json
import tempfile
import threading
import time
import unittest
from unittest import mock

import kai_drone
from kai_drone import KaiDroneController


def make_controller():
    ctrl = KaiDroneController.__new__(KaiDroneController)
    ctrl.lock = threading.Lock()
    ctrl.running = True
    ctrl.trim_roll = 0
    ctrl.trim_pitch = 0
    ctrl.trim_throttle = 0
    ctrl.trim_yaw = 0
    ctrl.packet_resting = ctrl._calc_dynamic_packet(128, 128, 128, 128, 0x00)
    ctrl.packet_takeoff = bytes.fromhex("66 14 80 80 80 80 01 00 00 00 00 00 00 00 00 00 00 00 01 99")
    ctrl.packet_land = ctrl.packet_takeoff
    ctrl.current_packet = ctrl.packet_resting
    ctrl.is_flying = False
    ctrl.flight_state = kai_drone.STATE_DISARMED
    ctrl.last_land_time = 0.0
    ctrl.last_toggle_time = 0.0
    ctrl.action_reset_timer = None
    ctrl.safe_land_thread = None
    ctrl.safe_land_stop_event = None
    ctrl.safe_land_confirm_event = None
    ctrl.safe_land_paused = False
    ctrl.climb_events = []
    ctrl._save_flight_state = lambda: None
    return ctrl


class SafeLandTests(unittest.TestCase):
    def test_takeoff_rejected_when_state_unknown(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_UNKNOWN
        ctrl.is_flying = True
        result = ctrl.execute_command("takeoff")
        self.assertFalse(result["success"])
        self.assertEqual(result["error"], "state_unknown_use_land")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_UNKNOWN)

    def test_takeoff_rejected_when_flying(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        result = ctrl.execute_command("takeoff")
        self.assertTrue(result["ignored"])
        self.assertEqual(result["action"], "already_flying")

    def test_takeoff_allowed_from_landed(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_LANDED
        ctrl.is_flying = False
        result = ctrl.execute_command("takeoff")
        self.assertTrue(result["success"])
        self.assertEqual(result["action"], "takeoff")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_FLYING)
        self.assertTrue(ctrl.is_flying)
        self.assertEqual(ctrl.current_packet, ctrl.packet_takeoff)
        if ctrl.action_reset_timer:
            ctrl.action_reset_timer.cancel()

    def test_land_from_flying_starts_safe_land_without_toggle(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        result = ctrl.execute_command("land")
        self.assertEqual(result["action"], "safe_land_started")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_SAFE_LAND)
        self.assertTrue(ctrl.is_flying)
        self.assertEqual(ctrl.current_packet[6], 0x00)
        self.assertNotEqual(ctrl.current_packet[6], 0x01)
        ctrl._stop_safe_land_thread()

    def test_second_land_confirms_touchdown_and_holds_stop(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        ctrl.safe_land_confirm_event = None
        result = ctrl.execute_command("land")
        self.assertEqual(result["action"], "land")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_LANDED)
        self.assertFalse(ctrl.is_flying)
        self.assertEqual(ctrl.current_packet[6], 0x02)

    def test_soft_land_from_flying_starts_safe_land(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        result = ctrl.execute_command("soft_land")
        self.assertEqual(result["action"], "safe_land_started")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_SAFE_LAND)
        self.assertEqual(ctrl.current_packet[6], 0x00)
        ctrl._stop_safe_land_thread()

    def test_movement_rejected_during_safe_land(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        result = ctrl.execute_command("forward 40")
        self.assertTrue(result["ignored"])
        self.assertEqual(result["action"], "safe_land_active")

    def test_movement_rejected_when_landed(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_LANDED
        ctrl.is_flying = False
        result = ctrl.execute_command("up 30")
        self.assertTrue(result["ignored"])
        self.assertEqual(result["action"], "not_flying")

    def test_kill_requires_force_while_airborne(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        result = ctrl.execute_command("kill")
        self.assertFalse(result["success"])
        self.assertEqual(result["error"], "kill_requires_force")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_FLYING)

    def test_kill_with_force_holds_stop(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        result = ctrl.execute_command("kill", force=True)
        self.assertEqual(result["action"], "hard_kill")
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_LANDED)
        self.assertEqual(ctrl.current_packet[6], 0x02)

    def test_climb_limit(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_FLYING
        ctrl.is_flying = True
        with mock.patch.object(ctrl, "_execute_braked_maneuver", return_value={"success": True, "action": "climb"}):
            for _ in range(kai_drone.CLIMB_LIMIT_COUNT):
                result = ctrl.execute_command("up 30")
                self.assertEqual(result["action"], "climb")
            limited = ctrl.execute_command("up 30")
        self.assertTrue(limited["ignored"])
        self.assertEqual(limited["action"], "climb_limited")

    def test_timeout_settles_then_holds_stop(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        stop_event = threading.Event()
        confirm_event = threading.Event()
        with mock.patch("kai_drone.SAFE_LAND_MAX_SECONDS", 0.05), \
             mock.patch("kai_drone.SAFE_LAND_SETTLE_SECONDS", 0.02):
            worker = threading.Thread(target=ctrl._safe_land_worker, args=(stop_event, confirm_event))
            worker.start()
            worker.join(timeout=1.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_LANDED)
        self.assertEqual(ctrl.current_packet[6], 0x02)

    def test_confirm_event_skips_remaining_descent(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        stop_event = threading.Event()
        confirm_event = threading.Event()
        worker = threading.Thread(target=ctrl._safe_land_worker, args=(stop_event, confirm_event))
        worker.start()
        time.sleep(0.02)
        confirm_event.set()
        worker.join(timeout=1.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_LANDED)
        self.assertEqual(ctrl.current_packet[6], 0x02)

    def test_stop_event_does_not_hold_stop(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        stop_event = threading.Event()
        confirm_event = threading.Event()
        stop_event.set()
        ctrl._safe_land_worker(stop_event, confirm_event)
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_SAFE_LAND)
        self.assertNotEqual(ctrl.current_packet[6], 0x02)

    def test_pause_and_resume(self):
        ctrl = make_controller()
        ctrl.flight_state = kai_drone.STATE_SAFE_LAND
        ctrl.is_flying = True
        self.assertTrue(ctrl._pause_safe_land(True))
        self.assertTrue(ctrl.safe_land_paused)
        self.assertEqual(ctrl.current_packet[6], 0x00)
        self.assertTrue(ctrl._pause_safe_land(False))
        self.assertFalse(ctrl.safe_land_paused)

    def test_state_restart_from_flying_is_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            path = td + "/drone_flight_state.json"
            with open(path, "w") as f:
                json.dump({"state": kai_drone.STATE_FLYING, "is_flying": True, "last_land_time": 123.0}, f)
            ctrl = make_controller()
            with mock.patch("kai_drone.FLIGHT_STATE_FILE", path):
                ctrl._load_flight_state()
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_UNKNOWN)
        self.assertTrue(ctrl.is_flying)
        self.assertEqual(ctrl.last_land_time, 123.0)
        self.assertEqual(ctrl.current_packet, ctrl.packet_resting)

    def test_state_restart_from_landed_stays_landed(self):
        with tempfile.TemporaryDirectory() as td:
            path = td + "/drone_flight_state.json"
            with open(path, "w") as f:
                json.dump({"state": kai_drone.STATE_LANDED, "is_flying": False, "last_land_time": 456.0}, f)
            ctrl = make_controller()
            with mock.patch("kai_drone.FLIGHT_STATE_FILE", path):
                ctrl._load_flight_state()
        self.assertEqual(ctrl.flight_state, kai_drone.STATE_LANDED)
        self.assertFalse(ctrl.is_flying)
        self.assertEqual(ctrl.last_land_time, 456.0)


if __name__ == "__main__":
    unittest.main()
