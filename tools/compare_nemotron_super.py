#!/usr/bin/env python3
"""Compare two NHSUv001 traces of the pinned LM Studio Super Q4_K_M export.

Every hidden value and logit must satisfy
abs(candidate - reference) <= atol + rtol * abs(reference).
Expert rank order and sampled greedy IDs must agree exactly.
"""

import argparse
from contextlib import contextmanager
import math
import os
import stat
import struct
import sys


REVISION = b"16410500b9bdc62081c34cc2dff52471e001f970"
PATTERN = "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME"
WIDTH, VOCAB = 4096, 131072
MAX_INPUTS, MAX_STEPS = 16, 4
NO_STOP = 0xFFFFFFFF
POSITION_BYTES = 88 * (16 + 4 * WIDTH) + 40 * 22 * 4 + 8 + 4 * VOCAB
MAX_BYTES = 68 + 4 * MAX_INPUTS + (MAX_INPUTS + MAX_STEPS - 1) * POSITION_BYTES + 16 + 4 * MAX_STEPS


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def capture(path):
    before = os.stat(path)
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
        raise ValueError(f"{path}: expected a regular trace file of at most {MAX_BYTES} bytes")

    def nonblocking(name, flags):
        # Avoid blocking if a FIFO replaces a regular file after stat.
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=nonblocking) as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or stamp(opened) != stamp(before):
            raise ValueError(f"{path}: file changed on open")
        yield stream
        if stream.read(1) or stream.tell() != opened.st_size:
            raise ValueError(f"{path}: trailing data or inconsistent length")
        if stamp(os.fstat(stream.fileno())) != stamp(opened):
            raise ValueError(f"{path}: file changed during comparison")


def read(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"{stream.name}: truncated at byte {stream.tell()}")
    return data


def unpack(stream, fmt):
    record = struct.Struct("<" + fmt)
    return record.unpack(read(stream, record.size))


def header(stream):
    magic, revision, count, steps, layers, width, vocab = unpack(stream, "8s40s5I")
    if (magic, revision, layers, width, vocab) != (b"NHSUv001", REVISION, 88, WIDTH, VOCAB):
        raise ValueError(f"{stream.name}: wrong Super format, revision or dimensions")
    if not 1 <= count <= MAX_INPUTS or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"{stream.name}: invalid prompt length or step limit")
    prompt = unpack(stream, f"{count}I")
    if any(token >= VOCAB for token in prompt):
        raise ValueError(f"{stream.name}: invalid prompt ID")
    return prompt, steps


def expect(stream, fmt, expected, where):
    actual = unpack(stream, fmt)
    for index, (a, b) in enumerate(zip(expected, actual, strict=True)):
        if a != b:
            raise ValueError(f"{stream.name}: {where}[{index}] expected {a!r}, got {b!r}")


def compare_row(left, right, count, where, atol, rtol):
    # Only one pair of rows is live. Both payloads have a fixed checked length.
    ref = struct.iter_unpack("<f", read(left, 4 * count))
    got = struct.iter_unpack("<f", read(right, 4 * count))
    best_x = best_y = -math.inf
    for i, ((x,), (y,)) in enumerate(zip(ref, got, strict=True)):
        if not math.isfinite(x) or not math.isfinite(y):
            bad = left if not math.isfinite(x) else right
            raise ValueError(f"{bad.name}: non-finite {where}[{i}]")
        limit = atol + rtol * abs(x)
        if abs(y - x) > limit:
            raise ValueError(f"{where}[{i}] reference {x:.9g}, candidate {y:.9g}, "
                             f"absolute error {abs(y - x):.9g} exceeds {limit:.9g}")
        # Strict > matches the writer's lowest-ID tie break.
        if x > best_x:
            best_x, ref_id = x, i
        if y > best_y:
            best_y, got_id = y, i
    return ref_id, got_id


def compare(reference, candidate, *, atol, rtol):
    for name, value in (("atol", atol), ("rtol", rtol)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and nonnegative")

    with capture(reference) as left, capture(candidate) as right:
        if os.path.samestat(os.fstat(left.fileno()), os.fstat(right.fileno())):
            raise ValueError("expected two distinct trace files")
        prompt, steps = header(left)
        if header(right) != (prompt, steps):
            raise ValueError("prompt IDs or step limits differ")
        generated = []
        stop = NO_STOP
        for pos in range(len(prompt) + steps - 1):
            for layer, kind in enumerate(PATTERN):
                where = f"position {pos}, layer {layer}"
                count = 22 if kind == "E" else 0
                expect(left, "4s3I", (b"BLK1", pos, layer, count), where)
                expect(right, "4s3I", (b"BLK1", pos, layer, count), where)
                if count:
                    ids = unpack(left, "22I")
                    if len(set(ids)) != count or max(ids) >= 512:
                        raise ValueError(f"{left.name}: invalid expert IDs at {where}")
                    expect(right, "22I", ids, f"{where} ordered expert IDs")
                compare_row(left, right, WIDTH, f"{where} hidden", atol, rtol)

            for stream in (left, right):
                expect(stream, "4sI", (b"LOG1", pos), f"position {pos} logits")
            a, b = compare_row(left, right, VOCAB, f"position {pos} logit", atol, rtol)
            if pos + 1 < len(prompt):
                continue
            if a != b:
                raise ValueError(f"position {pos} greedy ID mismatch: reference {a}, candidate {b}")
            if a in (11, 2):
                stop = a
                break
            generated.append(a)

        # Reconstruct the only legal footer from the scores. Never use a
        # reported count to size a read or to decide where to stop parsing.
        for stream in (left, right):
            expect(stream, "4s3I", (b"DONE", pos + 1, len(generated), stop), "footer")
            expect(stream, f"{len(generated)}I", tuple(generated), "generated IDs")
    return f"NHSUv001 positions={pos + 1} blocks={88 * (pos + 1)} atol={atol:g} rtol={rtol:g}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--atol", required=True, type=float)
    parser.add_argument("--rtol", required=True, type=float)
    args = parser.parse_args(argv)
    try:
        report = compare(args.reference, args.candidate, atol=args.atol, rtol=args.rtol)
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
