#!/usr/bin/env python3
"""Hard thermal kill-switch for a supervised benchmark command.

Hardware here is an AMD Ryzen AI MAX+ (Strix Halo) unified APU: CPU, GPU and NPU share
one die and one thermal envelope, with a 100C max safe temperature.  ``Tctl`` (k10temp)
is the only sensor that reflects that whole-die envelope -- the discrete ``amdgpu`` edge
reading runs cooler and is misleading for a safety decision, matching the operating
rationale already documented in exec-bog's `beholdd-server/src/thermal.rs`.

This tool does not replace that box-wide monitor -- it is a second, narrower net scoped
to one supervised process: it polls Tctl while the command runs and hard-aborts it the
moment Tctl reaches `--critical-c`, rather than trusting a graduated frequency cap to
land in time for a multi-hour unattended run.  A sensor read failure is treated as a
critical breach, not as 0C -- an unreadable sensor must not be read as "safe to proceed."

usage: thermal_guard.py [--warn-c N] [--critical-c N] [--poll-seconds N]
                         [--grace-seconds N] [--log PATH] -- <command> [args...]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_WARN_C = 75.0
DEFAULT_CRITICAL_C = 90.0
DEFAULT_POLL_SECONDS = 2.0
DEFAULT_GRACE_SECONDS = 5.0


class ThermalGuardError(ValueError):
    """The supervised run cannot proceed or could not be judged safe."""


def find_k10temp_input(hwmon_root="/sys/class/hwmon"):
    root = Path(hwmon_root)
    for entry in sorted(root.glob("hwmon*")):
        try:
            name = (entry / "name").read_text().strip()
        except OSError:
            continue
        if name == "k10temp":
            return entry / "temp1_input"
    raise ThermalGuardError(f"no k10temp hwmon sensor found under {hwmon_root}")


def read_tctl_c(path):
    raw = Path(path).read_text().strip()
    return int(raw) / 1000.0


def supervise(
    command,
    *,
    tctl_path=None,
    warn_c=DEFAULT_WARN_C,
    critical_c=DEFAULT_CRITICAL_C,
    poll_seconds=DEFAULT_POLL_SECONDS,
    grace_seconds=DEFAULT_GRACE_SECONDS,
    log_path=None,
    read_temp=None,
    sleep=time.sleep,
    clock=time.monotonic,
    popen=subprocess.Popen,
):
    """Run `command`, polling Tctl until it exits or a critical temperature is hit.

    Returns a JSON-serializable report. Never raises for a thermal abort or a normal
    child failure -- both are reported, not thrown. Raises `ThermalGuardError` only for
    a request that cannot be judged at all (empty command, invalid thresholds).
    """

    if not command:
        raise ThermalGuardError("no command given to supervise")
    if not (0.0 < warn_c < critical_c < 100.0):
        raise ThermalGuardError(
            f"thresholds must satisfy 0 < warn_c < critical_c < 100, got warn_c={warn_c}, "
            f"critical_c={critical_c}"
        )

    resolved_read_temp = read_temp
    if resolved_read_temp is None:
        sensor_path = tctl_path or find_k10temp_input()

        def resolved_read_temp():
            return read_tctl_c(sensor_path)

    def emit(record):
        if log_path is None:
            return
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    started = clock()
    process = popen(command)
    samples = 0
    max_tctl_c = None
    abort_reason = None
    exit_code = None

    while True:
        exit_code = process.poll()
        if exit_code is not None:
            break

        samples += 1
        elapsed_s = clock() - started
        try:
            tctl_c = resolved_read_temp()
        except OSError as error:
            emit(
                {
                    "sample": samples,
                    "elapsed_s": elapsed_s,
                    "tctl_c": None,
                    "sensor_ok": False,
                    "error": str(error),
                }
            )
            abort_reason = f"thermal sensor became unreadable ({error}); aborting as a fail-safe"
            break

        max_tctl_c = tctl_c if max_tctl_c is None else max(max_tctl_c, tctl_c)
        emit(
            {
                "sample": samples,
                "elapsed_s": elapsed_s,
                "tctl_c": tctl_c,
                "sensor_ok": True,
                "warn": tctl_c >= warn_c,
            }
        )

        if tctl_c >= critical_c:
            abort_reason = f"Tctl {tctl_c:.1f}C reached the critical threshold {critical_c:.1f}C"
            break

        sleep(poll_seconds)

    if abort_reason is not None:
        process.terminate()
        try:
            exit_code = process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait(timeout=grace_seconds)

    return {
        "ok": abort_reason is None,
        "aborted_for_heat": abort_reason is not None,
        "abort_reason": abort_reason,
        "max_tctl_c": max_tctl_c,
        "samples": samples,
        "exit_code": exit_code,
        "pid": process.pid,
    }


def split_command(argv):
    if "--" not in argv:
        raise ThermalGuardError("missing '--' separator before the supervised command")
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def parse_arguments(argv):
    own_args, command = split_command(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warn-c", type=float, default=DEFAULT_WARN_C)
    parser.add_argument("--critical-c", type=float, default=DEFAULT_CRITICAL_C)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--grace-seconds", type=float, default=DEFAULT_GRACE_SECONDS)
    parser.add_argument("--log", default=None)
    options = parser.parse_args(own_args)
    if not command:
        raise ThermalGuardError("no command given after '--'")
    return options, command


def main(argv=None):
    try:
        options, command = parse_arguments(sys.argv[1:] if argv is None else argv)
        report = supervise(
            command,
            warn_c=options.warn_c,
            critical_c=options.critical_c,
            poll_seconds=options.poll_seconds,
            grace_seconds=options.grace_seconds,
            log_path=options.log,
        )
    except ThermalGuardError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(2) from None

    print(json.dumps(report, sort_keys=True))
    if report["aborted_for_heat"]:
        raise SystemExit(1)
    raise SystemExit(report["exit_code"] if report["exit_code"] is not None else 1)


if __name__ == "__main__":
    main()
