#!/usr/bin/env python3
r"""Measure partition windows against the committed tree and fit split thresholds.

    python3 tools/builds.py setup timing build-census --option=-Dcpp_args=-DNYAV2_SEARCH_CENSUS
    NYAV2_DEPTH_TRACE=1 build-census/Source/App/nyav2enc -i clip.y4m --threads 1 \
        --frames 48 --preset 8 --speed-feature partition_refinement=0 --qp 145 -o out.ivf 2>clip145.log
    python3 tools/partition_depth.py --fit --regions regions.csv --trials nodes.csv clip145.log

Use one worker, the shared partition tree and 10-bit sources. Each row describes
a complete 32x32 region in a 64x64 motion area on an inter picture. Sides are in
pixels. Count a miss once per region even if several leaves are outside the
window. Distances count halvings past an endpoint. Wide misses compare against
the local window. An ancestor spanning several windows can still keep that leaf.
Use the normal preset with depth prediction off as the reference search.

Estimate a boundary from a 10% decrease in SAD with a changed reference or a
vector difference over one pixel. A flat region has source standard deviation
under four in eight-bit units. A pan has deviation at least 20, motion of two
pixels or more and less than 4% decrease in SAD. Flat takes precedence.
The trial CSV uses percent SAD reduction (gain), reduction in units of sqrt
lambda (delta), normalized SAD per side (error), and maximum vector difference
in full pixels (spread, using 32 for a reference change). Adjacent compares
against same-size neighbours inside the motion area. Sizes are the shorter
sides of left, above and co-located leaves at the top-left corner.

The fit sweeps paired thresholds for skipping the largest trial and stopping
at the smallest side. Strengths 1 to 3 increase coverage. Misses count local
winners excluded at each end. Lost bit equivalents divide excess RD cost by
the multiplier of the block. The numbers include nodes in losing branches and
measure each decision independently. Re-encode to measure the combined effect.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from math import isqrt
from pathlib import Path

MISSING = 2**32 - 1
INFEASIBLE = 2**61 - 1


def records(path):
    areas = {}
    leaves = {}
    nodes = {}
    with path.open('rb') as lines:
        for line in lines:
            if line.startswith(b'area '):
                frame, x, y, q, rd, layer, ref, *data = map(int, line.split()[1:])
                areas[frame, x, y] = (q, rd, layer, ref, list(zip(*[iter(data)] * 4, strict=True)))
            elif line.startswith(b'node '):
                frame, x, y, w, h, *node = map(int, line.split()[1:])
                if w == h and 16 <= w <= 64:
                    nodes[frame, x, y, w] = node
            elif line.startswith(b'leaf '):
                frame, x, y, w, h = map(int, line.split()[1:])
                if min(w, h) < 8:
                    raise ValueError(f"{path}: expected leaves of at least 8x8")
                for j in range(y, y + h, 8):
                    for i in range(x, x + w, 8):
                        leaves[frame, i, j] = min(w, h), max(w, h)
    if not areas:
        raise ValueError(f"{path}: no motion areas, check NYAV2_DEPTH_TRACE")
    return areas, nodes, leaves


def children(i):
    start, stride = (0, 1) if i == 0 else (1, 2) if i < 5 else (5, 4)
    row, col = divmod(i - start, stride)
    first = start + stride * stride + row * 4 * stride + col * 2
    return first, first + 1, first + stride * 2, first + stride * 2 + 1


QUADS = [children(i) for i in range(21)]


def predicted(motion, rd, index, level):
    def flat(i, side):
        sad = motion[i][0]
        return sad != MISSING and sad * sad * 2048 <= side**4 * rd * level

    def whole(i, side):
        return flat(i, side) and all(flat(j, side // 2) for j in QUADS[i])

    if whole(0, 64):
        return 64, 64
    if whole(index, 32):
        return 32, 32
    sides = [16 if whole(i, 16) else 8 for i in QUADS[index]]
    return min(sides), max(sides)


def signals(motion, index, size, rd):
    sad, ref, x, y = motion[index]
    child = [motion[j] for j in QUADS[index]]
    gain = sad - sum(m[0] for m in child)
    offsets = [max(abs(x - u), abs(y - v)) if r == ref else 32 for _, r, u, v in child]
    different = sum(d > 1 for d in offsets)
    spread = max(offsets)
    stride = 64 // size
    row, col = divmod(index - {64: 0, 32: 1, 16: 5}[size], stride)
    adjacent = 0
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if 0 <= col + dx < stride and 0 <= row + dy < stride:
            _, r, u, v = motion[index + dx + dy * stride]
            adjacent += r != ref or max(abs(x - u), abs(y - v)) > 1
    return (gain * 100 // max(1, sad), gain * 256 // isqrt(rd * 32),
            sad * 256 // (size * isqrt(rd * 32)), spread, max(abs(x), abs(y)), different, gain, adjacent)


def fit(stats, side, node, colocated, layer, rd, sad, gain, different):
    """Sweep both ends independently. The whole-block cost is known before descending.
    The lost cost of skipping NONE cannot be recovered from bounded child trials,
    so report its win count and the number of zero-residual exits it would remove.
    """
    whole, best, _, tries, _, left, above, _ = node
    if whole >= INFEASIBLE:
        return
    small = sum(0 < n < side for n in (left, above, colocated))
    top = layer >= 3
    votes = small + (gain * 8 >= sad) + (different >= 2) + top
    scale = side * isqrt(32 * rd)
    for strength in range(1, 4):
        if side >= 32:
            threshold = (6 if side == 64 else 8) - strength
            if votes >= 6 - strength + (side == 32) and 256 * gain >= scale * threshold:
                key = ('skip', side, strength)
                stats[key, 'n'] += 1
                stats[key, 'miss'] += whole == best
                stats[key, 'stops'] += tries == 1
        if side <= 32 and tries > 1:
            bits = 48 + 32 * (strength - 1) if side == 16 else 72 + 64 * (strength - 1)
            if small >= (2 if strength == 3 else 1) or 256 * gain > scale * (1, 2, 4)[strength - 1]:
                continue
            if different >= 2 and gain * 100 > sad * strength * 6:
                continue
            key = ('stop', side, strength)
            stats[key, 'eligible'] += 1
            if whole <= rd * (bits if top else bits * 5 // 4):
                stats[key, 'n'] += 1
                stats[key, 'miss'] += whole != best
                stats[key, 'loss'] += (whole - best) / rd


def analyze(path, regions, trials, stats):
    areas, nodes, leaves = records(path)
    counts = Counter()
    for (frame, x, y), (q, rd, layer, ref, motion) in areas.items():
        if len(motion) != 85:
            raise ValueError(f"{path}: incomplete motion record")
        if motion[0][0] == MISSING:
            continue
        for index in range(21):
            side = 64 if index == 0 else 32 if index < 5 else 16
            offset = index - {64: 0, 32: 1, 16: 5}[side]
            u = x + offset % (64 // side) * side
            v = y + offset // (64 // side) * side
            node = nodes.get((frame, u, v, side))
            if side != 32 and (not node or (not trials and stats is None)):
                continue
            gain, delta, error, spread, speed, different, raw, adjacent = signals(motion, index, side, rd)
            colocated = leaves.get((ref, u, v), (0,))[0]
            if stats is not None and node:
                fit(stats, side, node, colocated, layer, rd, motion[index][0], raw, different)
            if trials and node:
                whole, best, eob, tries, var, left, above, winner = node
                trials.writerow([path.stem, frame, u, v, side, q, rd, layer, gain, delta, error,
                                 spread, speed, left, above, colocated, whole, best, eob, tries, var, winner, adjacent])
            if side != 32:
                continue
            cells = [leaves[frame, i, j] for i in range(u, u + 32, 8) for j in range(v, v + 32, 8)]
            fine, coarse = min(c[0] for c in cells), max(c[1] for c in cells)
            # A skip at 64x64 often leaves no statistics at 32x32.
            var = node[4] if node else nodes[frame, x, y, 64][4]
            kind = ('flat' if var < 16 * 4**2 else 'boundary' if gain >= 10 and spread >= 2
                    else 'pan' if speed >= 2 and gain <= 3 and var >= 16 * 20**2 else 'other')
            row = [path.stem, frame, u, v, q, rd, layer, kind, fine, coarse]
            for label, level, above in [('1/2', 1, 4), ('3/4', 4, 1)]:
                small, large = predicted(motion, rd, index, level)
                low, high = small // 2, min(64, large * above)
                miss = max(0, low.bit_length() - fine.bit_length())
                wide = max(0, coarse.bit_length() - high.bit_length())
                row.extend([low, high, miss, wide])
                for group in ('all', kind):
                    counts[label, group, 'n'] += 1
                    counts[label, group, 'inside'] += max(miss, wide) == 0
                    if miss:
                        counts[label, group, miss] += 1
                    if wide:
                        counts[label, group, -wide] += 1
            if regions:
                regions.writerow(row)
    for label in ('1/2', '3/4'):
        for group in ('all', 'flat', 'boundary', 'pan', 'other'):
            n = counts[label, group, 'n']
            print(path.stem, label, group, n, *(counts[label, group, i] for i in ('inside', 1, 2, -1, -2, -3)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--regions', type=Path)
    parser.add_argument('--trials', type=Path)
    parser.add_argument('--fit', action='store_true', help='evaluate three sets of bounds on searched nodes')
    args = parser.parse_args()
    stats = Counter() if args.fit else None
    with ExitStack() as stack:
        def output(path, header):
            if not path:
                return None
            writer = csv.writer(stack.enter_context(path.open('w', newline='')))
            writer.writerow(header.split())
            return writer

        regions = output(args.regions, 'clip frame x y qindex rdmult layer kind fine coarse '
                         'low12 high12 miss12 wide12 low34 high34 miss34 wide34')
        trials = output(args.trials, 'clip frame x y side qindex rdmult layer gain delta error '
                        'spread speed left above colocated whole best eob tries var winner adjacent')
        print('clip level/window class regions inside finer1 finer2 coarser1 coarser2 coarser3')
        for path in args.paths:
            analyze(path, regions, trials, stats)
    if stats is not None:
        print('action side strength changes misses zero_or_flat_exits escapes lost_bit_equivalents')
        for key in sorted({key for key, _ in stats}):
            count = stats[key, 'n']
            print(*key, count, stats[key, 'miss'], stats[key, 'stops'],
                  stats[key, 'eligible'] - count if key[0] == 'stop' else '-',
                  round(stats[key, 'loss']) if key[0] == 'stop' else '-')


if __name__ == '__main__':
    main()
