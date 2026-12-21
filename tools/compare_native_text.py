#!/usr/bin/env python3
"""Compare two bounded, little-endian native CPU score captures.

Each score must satisfy abs(candidate - reference) <= atol + rtol * abs(reference).
Greedy IDs must match exactly, including any final stop. Nano records prefix
scores only. Positions are zero-based input or cached continuation positions.
The relative error is infinite for a nonzero deviation from a zero reference.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import stat
import struct
import sys


# Vocabulary width and the complete stop set used by each capture writer.
FORMATS = {
    b"PHI4v001": (100_352, (100_265, 100_257)),
    b"P4MNv001": (200_064, (200_020, 199_999)),
    b"Q3CNv001": (151_936, (151_645, 151_643, 151_662, 151_663, 151_664)),
    b"NH4Bv001": (131_072, ()),
}


@dataclass(frozen=True)
class Header:
    magic: bytes
    context: int
    prompt: tuple
    rows: int
    width: int

    def position(self, row):
        return row if self.magic == b"NH4Bv001" else len(self.prompt) - 1 + row


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"{stream.name}: truncated capture")
    return data


def u32(stream):
    return struct.unpack("<I", read_exact(stream, 4))[0]


def read_header(stream, size):
    magic = read_exact(stream, 8)
    if magic not in FORMATS:
        raise ValueError(f"{stream.name}: unknown capture format {magic!r}")
    width, stops = FORMATS[magic]
    context = 0
    if magic == b"PHI4v001":
        context = u32(stream)
        if context not in (16_384, 32_768):
            raise ValueError(f"{stream.name}: invalid Phi-4 context {context}")
    count = u32(stream)
    if not 1 <= count <= 16:
        raise ValueError(f"{stream.name}: invalid prompt length {count}")
    rows = u32(stream) if stops else count
    if stops and not 1 <= rows <= 4:
        raise ValueError(f"{stream.name}: invalid sampled row count {rows}")
    if u32(stream) != width:
        raise ValueError(f"{stream.name}: expected vocabulary width {width}")
    expected = stream.tell() + 4 * (count + rows * (width + bool(stops)))
    if size != expected:
        raise ValueError(f"{stream.name}: expected exactly {expected} bytes, found {size}")
    prompt = tuple(u32(stream) for _ in range(count))
    for i, token in enumerate(prompt):
        if token >= width:
            raise ValueError(f"{stream.name}: invalid prompt ID {token} at position {i}")
    return Header(magic, context, prompt, rows, width)


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def capture(path):
    before = os.stat(path)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{path}: expected a regular file")

    def nonblocking(name, flags):
        # A FIFO substituted between stat and open must not block the reader.
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=nonblocking) as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or stamp(opened) != stamp(before):
            raise ValueError(f"{path}: file changed on open")
        yield stream, read_header(stream, opened.st_size)
        if stream.read(1) or stream.tell() != opened.st_size or stamp(os.fstat(stream.fileno())) != stamp(opened):
            raise ValueError(f"{path}: trailing data or file changed during comparison")


def read_row(stream, header, row):
    stops = FORMATS[header.magic][1]
    chosen = u32(stream) if stops else None
    position = header.position(row)
    if chosen is not None:
        if chosen >= header.width:
            raise ValueError(f"{stream.name}: invalid chosen ID {chosen} at position {position}")
        if chosen in stops and row + 1 != header.rows:
            raise ValueError(f"{stream.name}: rows after stop {chosen} at position {position}")
    data = read_exact(stream, 4 * header.width)
    return chosen, struct.iter_unpack("<f", data)


def compare(reference, candidate, *, atol, rtol):
    for name, value in (("atol", atol), ("rtol", rtol)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be nonnegative and finite")

    first_id = first_diff = first_failure = None
    worst_abs = worst_rel = (-1.0, None)
    failures = 0
    with capture(reference) as (left, header), capture(candidate) as (right, other):
        if os.path.samestat(os.fstat(left.fileno()), os.fstat(right.fileno())):
            raise ValueError("expected two distinct capture files")
        for name in ("magic", "context", "width", "rows"):
            a, b = getattr(header, name), getattr(other, name)
            if a != b:
                raise ValueError(f"different {name}: reference {a}, candidate {b}")
        if len(header.prompt) != len(other.prompt):
            raise ValueError(f"different prompt length: {len(header.prompt)} vs {len(other.prompt)}")
        for position, (a, b) in enumerate(zip(header.prompt, other.prompt)):
            if a != b:
                raise ValueError(f"different prompt at position {position}: reference token {a}, candidate token {b}")

        for row in range(header.rows):
            position = header.position(row)
            ref_id, ref = read_row(left, header, row)
            got_id, got = read_row(right, header, row)
            if ref_id != got_id and first_id is None:
                first_id = f"position {position}, reference token {ref_id}, candidate token {got_id}"

            # Strict > preserves the lowest-index winner on equal maxima.
            ref_max = got_max = 0
            best_ref = best_got = -math.inf
            for token, ((x,), (y,)) in enumerate(zip(ref, got, strict=True)):
                if not math.isfinite(x) or not math.isfinite(y):
                    path = reference if not math.isfinite(x) else candidate
                    raise ValueError(f"{path}: non-finite score at position {position}, token {token}")
                if x > best_ref:
                    best_ref, ref_max = x, token
                if y > best_got:
                    best_got, got_max = y, token
                error = abs(y - x)
                relative = error / abs(x) if x else (math.inf if error else 0.0)
                if error > worst_abs[0]:
                    worst_abs = error, (position, token)
                if relative > worst_rel[0]:
                    worst_rel = relative, (position, token)
                if error and first_diff is None:
                    first_diff = f"position {position}, token {token}, reference {x:.9g}, candidate {y:.9g}"
                if error > atol + rtol * abs(x):
                    failures += 1
                    if first_failure is None:
                        first_failure = f"position {position}, token {token}, reference {x:.9g}, candidate {y:.9g}"

            for path, chosen, best in ((reference, ref_id, ref_max), (candidate, got_id, got_max)):
                if chosen is not None and chosen != best:
                    raise ValueError(f"{path}: chosen ID {chosen} at position {position}, greedy argmax {best}")

    lines = [f"{header.magic.decode()} rows={header.rows} scores={header.rows * header.width} "
             f"atol={atol:g} rtol={rtol:g} outside_tolerance={failures}"]
    if first_id:
        lines.append(f"first chosen ID mismatch: {first_id}")
    if first_diff:
        lines.append(f"first score difference: {first_diff}")
    if first_failure:
        lines.append(f"first score outside tolerance: {first_failure}")
    for label, (error, (position, token)) in (("max_abs", worst_abs), ("max_rel", worst_rel)):
        lines.append(f"{label}={error:.9g} at position {position}, token {token}")
    report = "\n".join(lines)
    if failures or first_id:
        raise ValueError(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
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
