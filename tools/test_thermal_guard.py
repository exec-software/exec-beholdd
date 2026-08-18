import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import thermal_guard as guard


class FakeProcess:
    """Stands in for `subprocess.Popen` without spawning anything real."""

    def __init__(self, exit_after=None, exit_code=0, pid=4321, stubborn=False):
        self.pid = pid
        self.stubborn = stubborn
        self.terminated = False
        self.kill_called = False
        self._polls = 0
        self._exit_after = exit_after
        self._exit_code = exit_code
        self._terminated_code = None
        self._killed_code = None

    def poll(self):
        self._polls += 1
        if self._killed_code is not None:
            return self._killed_code
        if self._terminated_code is not None:
            return self._terminated_code
        if self._exit_after is not None and self._polls >= self._exit_after:
            return self._exit_code
        return None

    def terminate(self):
        self.terminated = True
        if not self.stubborn:
            self._terminated_code = -15

    def kill(self):
        self.kill_called = True
        self._killed_code = -9

    def wait(self, timeout=None):
        if self._killed_code is not None:
            return self._killed_code
        if self._terminated_code is not None:
            return self._terminated_code
        raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)


def temps(*values):
    return iter(values).__next__


class ThermalGuardTests(unittest.TestCase):
    def test_child_that_finishes_on_its_own_is_never_touched(self):
        process = FakeProcess(exit_after=3, exit_code=0)
        report = guard.supervise(
            ["irrelevant"],
            read_temp=temps(60.0, 61.0),
            sleep=lambda seconds: None,
            popen=lambda command: process,
        )
        self.assertEqual(report["ok"], True)
        self.assertEqual(report["aborted_for_heat"], False)
        self.assertIsNone(report["abort_reason"])
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["samples"], 2)
        self.assertEqual(report["max_tctl_c"], 61.0)
        self.assertFalse(process.terminated)
        self.assertFalse(process.kill_called)

    def test_a_nonzero_child_exit_is_reported_without_being_treated_as_a_thermal_event(self):
        process = FakeProcess(exit_after=2, exit_code=7)
        report = guard.supervise(
            ["irrelevant"],
            read_temp=temps(60.0),
            sleep=lambda seconds: None,
            popen=lambda command: process,
        )
        self.assertTrue(report["ok"])
        self.assertFalse(report["aborted_for_heat"])
        self.assertEqual(report["exit_code"], 7)

    def test_reaching_the_critical_threshold_terminates_the_child(self):
        process = FakeProcess(exit_after=None)
        report = guard.supervise(
            ["irrelevant"],
            critical_c=90.0,
            read_temp=temps(70.0, 80.0, 91.0),
            sleep=lambda seconds: None,
            popen=lambda command: process,
        )
        self.assertFalse(report["ok"])
        self.assertTrue(report["aborted_for_heat"])
        self.assertIn("91.0", report["abort_reason"])
        self.assertIn("90.0", report["abort_reason"])
        self.assertEqual(report["samples"], 3)
        self.assertEqual(report["max_tctl_c"], 91.0)
        self.assertTrue(process.terminated)
        self.assertFalse(process.kill_called)
        self.assertEqual(report["exit_code"], -15)

    def test_a_child_that_ignores_termination_is_killed_after_the_grace_period(self):
        process = FakeProcess(exit_after=None, stubborn=True)
        report = guard.supervise(
            ["irrelevant"],
            critical_c=90.0,
            grace_seconds=0.01,
            read_temp=temps(95.0),
            sleep=lambda seconds: None,
            popen=lambda command: process,
        )
        self.assertTrue(report["aborted_for_heat"])
        self.assertTrue(process.terminated)
        self.assertTrue(process.kill_called)
        self.assertEqual(report["exit_code"], -9)

    def test_an_unreadable_sensor_aborts_rather_than_assuming_a_safe_temperature(self):
        process = FakeProcess(exit_after=None)

        def failing_read():
            raise OSError("sensor vanished")

        report = guard.supervise(
            ["irrelevant"],
            read_temp=failing_read,
            sleep=lambda seconds: None,
            popen=lambda command: process,
        )
        self.assertTrue(report["aborted_for_heat"])
        self.assertIn("unreadable", report["abort_reason"])
        self.assertTrue(process.terminated)
        self.assertIsNone(report["max_tctl_c"])

    def test_thresholds_and_command_are_validated_before_anything_runs(self):
        with self.assertRaises(guard.ThermalGuardError):
            guard.supervise([], read_temp=temps(60.0))
        with self.assertRaises(guard.ThermalGuardError):
            guard.supervise(["x"], warn_c=90.0, critical_c=75.0, read_temp=temps(60.0))
        with self.assertRaises(guard.ThermalGuardError):
            guard.supervise(["x"], warn_c=95.0, critical_c=100.0, read_temp=temps(60.0))

    def test_log_path_receives_one_json_line_per_sample(self):
        process = FakeProcess(exit_after=3, exit_code=0)
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "thermal.jsonl"
            guard.supervise(
                ["irrelevant"],
                warn_c=50.0,
                read_temp=temps(60.0, 61.0),
                sleep=lambda seconds: None,
                popen=lambda command: process,
                log_path=log_path,
            )
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertEqual(first["tctl_c"], 60.0)
            self.assertTrue(first["sensor_ok"])
            self.assertTrue(first["warn"])

    def test_split_command_requires_an_explicit_separator(self):
        with self.assertRaises(guard.ThermalGuardError):
            guard.split_command(["--warn-c", "80"])
        own, command = guard.split_command(["--warn-c", "80", "--", "decode", "a.gguf"])
        self.assertEqual(own, ["--warn-c", "80"])
        self.assertEqual(command, ["decode", "a.gguf"])

    def test_parse_arguments_rejects_an_empty_command(self):
        with self.assertRaises(guard.ThermalGuardError):
            guard.parse_arguments(["--warn-c", "80", "--"])

    def test_read_tctl_c_converts_millidegrees(self):
        with tempfile.TemporaryDirectory() as directory:
            sensor = Path(directory) / "temp1_input"
            sensor.write_text("67625\n", encoding="utf-8")
            self.assertEqual(guard.read_tctl_c(sensor), 67.625)

    def test_find_k10temp_input_locates_the_right_hwmon_entry_and_ignores_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hwmon0").mkdir()
            (root / "hwmon0" / "name").write_text("acpitz\n", encoding="utf-8")
            (root / "hwmon1").mkdir()
            (root / "hwmon1" / "name").write_text("k10temp\n", encoding="utf-8")
            found = guard.find_k10temp_input(hwmon_root=root)
            self.assertEqual(found, root / "hwmon1" / "temp1_input")

    def test_find_k10temp_input_fails_loudly_when_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hwmon0").mkdir()
            (root / "hwmon0" / "name").write_text("acpitz\n", encoding="utf-8")
            with self.assertRaises(guard.ThermalGuardError):
                guard.find_k10temp_input(hwmon_root=root)


if __name__ == "__main__":
    unittest.main()
