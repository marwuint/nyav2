#!/usr/bin/env python3
"""Summarize one encoder worker trace. See Docs/architecture.md for capture and attribution.

    python3 tools/worker_trace.py FILE [--timeline intervals.csv] [--instructions samples.txt] [--json]

The timeline has one row per change of state. A worker column holds a queue state or
stage(picture,row,col). Times in the original records are steady-clock nanoseconds,
followed by worker (-1 for input), event, display picture, stage, row and column.
Negative rows denote ordered process (-1), finish or wake (-2), flush (-3).
admit carries decode order and layer. ref and cdf carry the source display number
in the stage field.
"""
import argparse
import bisect
import collections
import csv
import json
from pathlib import Path

STAGES = """input analysis decision motion lookahead source manager rate config encdec
            db-search db cdef-search cdef ccso-search ccso lr-search lr gdf-search gdf
            entropy packet""".split()
MS = 1_000_000


def events(path):
    for line in path.read_text().splitlines():
        time, worker, kind, picture, stage, row, col = line.split()
        yield int(time), int(worker), kind, int(picture), int(stage), int(row), int(col)


def instruction_counts(records, samples):
    """Match perf script --ns -F pid,tid,time,period to one worker's stage intervals."""
    intervals = []
    inter = set()
    layers = {}
    for t, worker, kind, picture, _, row, _ in records:
        if worker > 0:
            raise ValueError('instruction attribution requires --threads 1')
        if kind == 'admit':
            layers[picture] = row
        elif kind == 'ref':
            inter.add(picture)
        elif kind in ('begin', 'end'):
            intervals.append((t, picture))
    times = [t for t, _ in intervals]
    by_picture = collections.Counter()
    by_layer = collections.Counter()
    unattributed = 0
    for line in samples:
        task, stamp, period = line.split()
        pid, tid = task.split('/')
        time = int(stamp.removesuffix(':').replace('.', ''))
        i = bisect.bisect_right(times, time) - 1
        # The input thread can run during a worker interval. Wake, flush, queue and
        # startup work have no display picture.
        if pid == tid or i < 0 or intervals[i][1] < 0:
            unattributed += int(period)
            continue
        _, picture = intervals[i]
        by_picture[picture] += int(period)
        by_layer[str(layers[picture]) if picture in inter else 'key'] += int(period)
    if not by_picture:
        raise ValueError('no instruction samples matched the trace')
    return dict(picture=by_picture, layer=by_layer, unattributed=unattributed)


def critical_path(units, order, dependencies):
    """Longest duration path from admission, with infinite workers and pools.

    Includes per-picture joins, deblocking's two passes, the SB wavefront and actual
    reconstruction/CDF edges. Durations include preemption but exclude queue delay.
    """
    ready = {}
    pictures = {}
    for picture in sorted(order, key=order.get):
        elapsed, chain = max((ready[edge] for edge in dependencies[picture]), default=(0, []))
        chain = chain + [picture]
        row = {}
        for stage in range(7, 21):
            grid = units[picture, stage]
            done = {}
            for (r, c), duration in sorted(grid.items()):
                if r < 0:
                    continue
                start = 0
                if stage == 9:
                    start = max(done.get((r, c - 1), 0),
                                done.get((r - 1, c + 1), done.get((r - 1, c), 0)))
                if stage == 11 and c == 1:
                    start = max(done[r, 0], done.get((r - 1, 0), 0))
                done[r, c] = start + duration
            span = max(done.values()) + grid[-2, -1]
            elapsed += span
            row[STAGES[stage]] = round(span / MS, 3)
            if stage in (19, 20):
                ready[picture, stage] = elapsed, chain
        pictures[picture] = row
    span, chain = max(ready.values())
    return dict(chain=chain, span_ms=round(span / MS, 3), picture_ms=pictures)


def reference_waits(admitted, started, dependencies, bounds):
    """Split admission delay at reconstruction and CDF publication.

    A source can wake the manager shortly before the publishing finish returns.
    Clamp each estimated publication to the actual start of the dependent.
    Picture waits can overlap and are separate from the idle worker budget.
    """
    delays = {}
    for picture, begin in admitted.items():
        end = started[picture]
        waits = {}
        for stage, name in ((19, 'reconstruction'), (20, 'cdf')):
            ready = max((bounds[edge][1] for edge in dependencies[picture] if edge[1] == stage),
                        default=begin)
            stop = min(end, max(begin, ready))
            waits[name] = round((stop - begin) / MS, 3)
            begin = stop
        waits['dispatch_or_pool'] = round((end - begin) / MS, 3)
        delays[picture] = waits
    return delays


def cause(active, waiting, pooled, held, eos):
    # A worker has no assigned picture while idle. Attribute unused capacity to the
    # executing frontier, keeping the manager's reason for holding other pictures.
    if pooled:
        return 'pool'
    if active[9]:
        return 'wavefront+references' if waiting else 'wavefront'
    if active[20]:
        return 'entropy'
    if active[19, -2]:
        return 'reference publication'
    if any(active[i] for i in range(10, 20)):
        return 'filter barrier'
    for i in (8, 7, 6, 5, 4, 3, 2, 1, 0, 21):
        if active[i]:
            return STAGES[i]
    if waiting:
        return 'references'
    for stage in (4, 2):
        if held[stage]:
            return f'{STAGES[stage]} hold'
    return 'scheduler' if eos else 'reader'


def worker_state(worker, current, begin):
    state = current.get(worker, 'starting')
    if worker not in begin or state in ('submit', 'lock'):
        return state
    _, picture, stage, row, col = begin[worker]
    return f'{STAGES[stage]}({picture},{row},{col})'


def analyze(records, timeline=None):
    records.sort(key=lambda event: event[0])
    workers = 1 + max(e[1] for e in records)
    first = next(t for t, _, k, *_ in records if k == 'input')
    last = max(t for t, _, k, *_ in records if k == 'end')
    elapsed = last - first
    states = collections.Counter()
    current = {}
    active = collections.Counter()
    pictures = collections.Counter()
    waiting, pooled = set(), set()
    held = {2: set(), 4: set()}
    track_holds = any(e[2] == 'emit' for e in records)
    serial = collections.Counter()
    idle = collections.Counter()
    busy = collections.Counter()
    work = collections.Counter()
    front = collections.Counter()
    units = collections.defaultdict(dict)
    bounds = {}
    order = {}
    admitted = {}
    started = {}
    dependencies = collections.defaultdict(set)
    begin = {}
    eos = False
    previous = first
    queue = 0
    if timeline:
        timeline.writerow(['start_ms', 'duration_ms', 'runnable', 'queued', 'waiting',
                           'reference_blocked', 'pool_blocked', 'decision_pending',
                           'lookahead_pending', 'frontier', 'encdec_pictures',
                           *(f'worker_{i}' for i in range(workers))])
    for t, worker, kind, picture, stage, row, col in records:
        if t > last:
            break
        if t > previous:
            dt = t - previous
            reason = cause(active, waiting, pooled, held, eos)
            sleeping = states['wait']
            dispatch = min(sleeping, queue)
            idle[reason] += (sleeping - dispatch) * dt
            idle['ready queue'] += dispatch * dt
            idle['queue lock'] += (states['lock'] + states['submit']) * dt
            running = workers - sleeping - states['lock'] - states['submit']
            busy[running] += dt
            front[sum(n > 0 for n in pictures.values())] += dt
            if timeline:
                timeline.writerow([(previous-first)/MS, dt/MS, running, queue, sleeping,
                                   len(waiting), len(pooled), len(held[2]), len(held[4]), reason,
                                   ' '.join(str(p) for p in pictures if pictures[p]),
                                   *(worker_state(i, current, begin) for i in range(workers))])
            previous = t
        if kind == 'eos':
            eos = True
        elif kind == 'admit':
            order[picture] = stage
            admitted[picture] = t
        elif kind in ('ref', 'cdf'):
            dependencies[picture].add((stage, 19 if kind == 'ref' else 20))
        elif kind == 'blocked':
            waiting.add(picture)
        elif kind in ('start', 'pool'):
            waiting.discard(picture)
            if kind == 'pool':
                pooled.add(picture)
            else:
                pooled.discard(picture)
                started[picture] = t
        elif kind == 'emit' and stage in held:
            held[stage].discard(picture)
        elif kind == 'begin':
            if track_holds and stage in held and row == -1:
                held[stage].add(picture)
            begin[worker] = t, picture, stage, row, col
            active[stage] += 1
            active[stage, row] += 1
            if stage == 9:
                pictures[picture] += 1
        elif kind == 'end':
            start, p, s, r, c = begin.pop(worker)
            active[s] -= 1
            active[s, r] -= 1
            if s == 9:
                pictures[p] -= 1
            work[STAGES[s]] += t - start
            # Ordered calls, joins, source operations, configuration and one
            # tile writer for the single-tile Amdahl estimate.
            if r < 0 or s in (5, 8) or (s == 20 and r == 0):
                serial[STAGES[s]] += t - start
            if 7 <= s <= 20:
                units[p, s][r, c] = t - start
                bounds[p, s] = min(bounds.get((p, s), (start,))[0], start), t
        if kind == 'enqueue':
            queue += 1
        elif kind == 'take':
            queue -= 1
        if worker >= 0 and kind in ('wait', 'take', 'lock', 'submit', 'enqueue'):
            states[current.get(worker)] -= 1
            current[worker] = kind
            states[kind] += 1
    total_idle = sum(idle.values())
    assert total_idle + sum(n * dt for n, dt in busy.items()) == elapsed * workers
    filters = {p: round((bounds[p, 19][1] - bounds[p, 9][1])/MS, 3) for p in order}
    barriers = {STAGES[s]: {p: round((bounds[p, s][1] - bounds[p, s-1][1])/MS, 3)
                            for p in order} for s in range(10, 20)}
    return dict(workers=workers, elapsed_ms=round(elapsed/MS, 3),
                runnable=round(workers-total_idle/elapsed, 3),
                runnable_ms={n: round(dt/MS, 3) for n, dt in sorted(busy.items())},
                encdec_pictures_ms={n: round(dt/MS, 3) for n, dt in sorted(front.items())},
                idle_ms={k: round(dt/MS, 3) for k, dt in idle.most_common() if dt},
                idle_pct={k: round(100*dt/total_idle, 2) for k, dt in idle.most_common() if dt},
                work_ms={k: round(dt/MS, 3) for k, dt in work.most_common()},
                serial_ms={k: round(dt/MS, 3) for k, dt in serial.most_common()},
                filter_chain_ms=filters, filter_barriers_ms=barriers,
                admission_ms=reference_waits(admitted, started, dependencies, bounds),
                critical=critical_path(units, order, dependencies))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--timeline', type=Path)
    parser.add_argument('--instructions', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    records = list(events(args.file))
    if args.timeline:
        with args.timeline.open('w', newline='') as out:
            result = analyze(records, csv.writer(out))
    else:
        result = analyze(records)
    if args.instructions:
        with args.instructions.open() as samples:
            result['instructions'] = instruction_counts(records, samples)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            if key not in ('critical', 'filter_barriers_ms'):
                print(key, value)
        critical = result['critical']
        print('critical path (ms)', critical['span_ms'], 'pictures', critical['chain'])
        for p in critical['chain']:
            print(p, critical['picture_ms'][p])


if __name__ == '__main__':
    main()
