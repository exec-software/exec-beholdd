#!/usr/bin/env python3
"""Run one supervised offline Qwen3-VL probe with no worker or tool on PATH."""

import argparse
from pathlib import Path
import subprocess
import tempfile


COLORS = {"red": bytes((255, 0, 0)), "blue": bytes((0, 0, 255))}
QUESTION = "Red or blue? One word only."


def probe(binary, model, projector, test):
    binary, model, projector = (path.resolve(strict=True) for path in (binary, model, projector))
    with tempfile.TemporaryDirectory(prefix="beholdd-vision-") as work:
        root = Path(work)
        empty = root / "empty"
        empty.mkdir()
        image = root / "still.ppm"
        # Keep the name, dimensions, question and chat tokens identical.
        rgb = COLORS.get(test, COLORS["red"])
        image.write_bytes(b"P6\n32 32\n255\n" + rgb * 1024)

        def run(*, question=QUESTION, encoder=projector, options=(), error=None):
            result = subprocess.run(
                [binary, "vision", "--model", model, "--projector", encoder,
                 "--image", image, "--prompt", question, "--max-tokens", "3", *options],
                cwd=root, capture_output=True, text=True,
                env={"PATH": str(empty), "HOME": work, "BEHOLDD_HOME": work},
                timeout=280 if error is None else 30,
            )
            if error is not None:
                if result.returncode != 1 or result.stdout or error not in result.stderr:
                    raise RuntimeError(f"expected refusal containing {error!r}, got {result!r}")
            elif result.returncode or result.stdout.strip().lower().rstrip(".!") != test:
                raise RuntimeError(f"expected {test!r}, got {result!r}")
            return result.stdout.strip()

        if test == "refusal":
            run(question="<|image_pad|>", error="control tokens")
            run(encoder=model, error="unsupported projector")
            run(options=("--memory-budget-bytes", str(700 << 20)), error="exceeding budget")
            image.write_bytes(image.read_bytes()[:-1])
            run(error="raster length")
            print("PASS: rejected injected controls, language-only projector, low budget and short image")
        else:
            answer = run()
            print(f"PASS: {test} pixels, {QUESTION!r} -> {answer!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("binary", "model", "projector"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--probe", choices=[*COLORS, "refusal"], required=True)
    args = parser.parse_args()
    probe(args.binary, args.model, args.projector, args.probe)
