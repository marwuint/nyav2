#!/usr/bin/env python3
"""Train, score and export the partition model.

    tools/train/partition.py check LABELS
    tools/train/partition.py train LABELS OUT [--pictures intra|inter] [--rollout MODEL.npz]
    tools/train/partition.py curve LABELS MODEL.npz [--pictures intra|inter] [--all-clips]
    tools/train/partition.py export MODEL.npz LABELS NAME [--models DIR]

LABELS is a directory of `tools/train/labels.py record`. The encoder asks the model before each
partition of a block the preset proposes (of NONE, HORZ, VERT, SPLIT) whether to try it, with
inputs from the source, motion estimation, the neighbours and the partitions tried so far
(Source/Lib/Codec/learned_partition.hpp). A row holds what each of those partitions costs
when it is searched to the end, so the loss is the cost of a wrong answer, not its count,
and regret and work are relative to the preset's own search.

Loss. Leaving partition c out costs r = max(0, cheapest other - cost of c), the regret, and
saves the work w of searching it. A cost is divided by the rate multiplier of its picture, so
that it counts as bits and a loss on a picture that others refer to weighs as much as the
encoder's own lambdas say. With both scaled to the clip's average per sample, the model
minimises r * softplus(-s) + w * softplus(s), whose optimum is s = ln(E[r] / w): the
expected regret per unit of work saved. One threshold on s is then the Lagrangian trade
between quality and speed, and each speed-feature level is one threshold.

`train` fits on the clips outside `clips.VALIDATION`. The first fit takes its states from the
recorded search with earlier partitions dropped at random; `--rollout` replays the trees
under a fitted model instead, so the next fit sees the states and subtree costs that model
produces. `curve` replays the recorded trees under the model at a range of thresholds and
prints regret (cost increase of the coded trees over the preset's) against work (search time
of the blocks still reached, of the preset's), on the validation clips unless --all-clips. `export` quantises the model with
tools/nn_export.py and reports how far the integer scores are from the float ones.

`check` verifies that this file computes the progress inputs exactly as the encoder does and
that the trees are complete. Needs NumPy and PyTorch (CPU is enough).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# The layout of Source/Lib/Codec/search_labels.hpp and learned_partition.hpp.
META = 11
STATIC = 35
NONE_RAW = 8
SLOTS = 4  # NONE, HORZ, VERT, SPLIT
PROGRESS = 21
COLUMNS = META + STATIC + NONE_RAW + 3 * SLOTS + PROGRESS + 1
INPUTS = STATIC + PROGRESS
C_STATIC = META
C_NONE = C_STATIC + STATIC
C_COST = C_NONE + NONE_RAW
C_TIME = C_COST + SLOTS
C_LAST = C_TIME + 2 * SLOTS
C_LAST_SLOT = C_LAST + PROGRESS
# The order the search tries the partitions in, as slots.
ORDER = (0, 3, 1, 2)
FEATURE_SET = "nyav2_partition_v1"
# In the order of `SearchModel` (Source/Lib/Nn/search_models.hpp).
SEARCH_MODELS = ("partition_intra", "partition_inter")
# Scores are compared with ln(regret per work); these thresholds span the useful range.
THRESHOLDS = (-7.0, -6.0, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, 0.0)


def log2_q4(values: np.ndarray) -> np.ndarray:
    """floor(16 * log2(v + 1)) exactly as `nyav2::log2_q4` computes it."""
    v = values.astype(np.uint64) + np.uint64(1)
    whole = np.zeros(v.shape, dtype=np.uint64)
    rest = v.copy()
    for step in (32, 16, 8, 4, 2, 1):
        moved = rest >> np.uint64(step)
        take = moved != 0
        whole += take.astype(np.uint64) * np.uint64(step)
        rest = np.where(take, moved, rest)
    up = np.uint64(31) - np.minimum(whole, np.uint64(31))
    down = np.maximum(whole, np.uint64(31)) - np.uint64(31)
    mantissa = (v >> down) << up
    result = whole << np.uint64(16)
    for bit in range(15, -1, -1):
        mantissa = (mantissa * mantissa) >> np.uint64(31)
        carry = mantissa >= np.uint64(1 << 32)
        mantissa = np.where(carry, mantissa >> np.uint64(1), mantissa)
        result |= carry.astype(np.uint64) << np.uint64(bit)
    return (result >> np.uint64(12)).astype(np.int32)


class Run:
    """The rows of one encode as a forest: every block of the sampled superblocks."""

    def __init__(self, path: pathlib.Path) -> None:
        self.info = json.loads(path.with_suffix("").with_suffix(".json").read_text(encoding="utf-8"))
        header = np.fromfile(path, dtype=np.uint32, count=4)
        if header[3] != COLUMNS:
            raise ValueError(f"{path}: {header[3]} columns, this file reads {COLUMNS}")
        rows = np.fromfile(path, dtype=np.int64, offset=16).reshape(-1, COLUMNS)
        self.name = path.name.split(".")[0]
        self.frame = rows[:, 0]
        self.x, self.y, self.w, self.h = (rows[:, i] for i in range(1, 5))
        self.inter = (rows[:, 5] & 1) != 0
        self.decides = (rows[:, 5] & 2) != 0
        self.stops = (rows[:, 5] & 4) != 0
        self.rdmult = rows[:, 8]
        self.depth = rows[:, 9]
        self.static = rows[:, C_STATIC : C_STATIC + STATIC].astype(np.int32)
        self.none_raw = rows[:, C_NONE : C_NONE + NONE_RAW]
        cost = rows[:, C_COST : C_COST + SLOTS]
        self.candidate = cost != -1
        self.cost = np.where(cost >= 0, cost, np.inf).astype(np.float64)
        # Search time of each partition after the ones before it, without a bound and with
        # the bound of the best so far; of NONE both are the time to code the block.
        self.slot_time = rows[:, C_TIME : C_TIME + SLOTS].astype(np.float64)
        self.bounded_time = rows[:, C_TIME + SLOTS : C_TIME + 2 * SLOTS].astype(np.float64)
        self.time = self.slot_time[:, 0]
        self.last = rows[:, C_LAST : C_LAST + PROGRESS].astype(np.int32)
        self.last_slot = rows[:, C_LAST_SLOT]
        self.area = self.w * self.h
        self.count = len(rows)
        self.preset_time = None
        self.link()

    def key(self, x, y, w, h) -> np.ndarray:
        log_w = np.log2(w).astype(np.int64)
        log_h = np.log2(h).astype(np.int64)
        return ((((self.frame << 14 | x) << 14 | y) << 4 | log_w) << 4) | log_h

    def link(self) -> None:
        keys = self.key(self.x, self.y, self.w, self.h)
        order = np.argsort(keys)
        ordered = keys[order]
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError(f"{self.name}: a block was recorded twice")
        width, height = self.info["width"], self.info["height"]
        # children[n, slot, k]: row of the k-th block of the partition, -1 where there is none
        # (outside the picture, or fewer blocks). `missing` counts blocks that should exist.
        self.children = np.full((self.count, SLOTS, 4), -1, dtype=np.int64)
        self.missing = 0
        half_w, half_h = self.w // 2, self.h // 2
        zero = np.zeros_like(self.x)
        parts = {
            1: [(zero, zero, self.w, half_h), (zero, half_h, self.w, half_h)],
            2: [(zero, zero, half_w, self.h), (half_w, zero, half_w, self.h)],
            3: [(i * half_w, j * half_h, half_w, half_h) for j in (0, 1) for i in (0, 1)],
        }
        for slot, blocks in parts.items():
            for k, (dx, dy, w, h) in enumerate(blocks):
                x, y = self.x + dx, self.y + dy
                wanted = self.candidate[:, slot] & (x < width) & (y < height)
                child = self.key(x, y, np.maximum(w, 1), np.maximum(h, 1))
                at = np.minimum(np.searchsorted(ordered, child), self.count - 1)
                found = wanted & (ordered[at] == child)
                self.children[found, slot, k] = order[at[found]]
                self.missing += int(np.sum(wanted & ~found))
        self.best = self.cost.min(axis=1)
        # The first strict minimum in the order of the search.
        self.winner = np.full(self.count, -1, dtype=np.int64)
        for slot in reversed(ORDER):
            self.winner[(self.cost[:, slot] == self.best) & np.isfinite(self.best)] = slot
        self.roots = self.depth == 0
        self.by_area = [np.flatnonzero(self.area == a) for a in np.unique(self.area)]
        root_area = float(np.sum(self.area[self.roots]))
        # The clip's cost and search time per luma sample: the units of regret and work. A cost
        # counts in units of its picture's rate multiplier, that is as the bits it is worth
        # there: the pictures many others refer to have the smaller multiplier.
        self.bits = 1.0 / self.rdmult.astype(np.float64)
        self.cost_unit = float(np.sum((self.best * self.bits)[self.roots])) / root_area
        self.time_unit = float(np.sum(self.time)) / root_area

    def preset_subtree_time(self) -> np.ndarray:
        if self.preset_time is None:
            self.preset_time = Replay(self, stops=False).subtree_time
        return self.preset_time

    def child_sum(self, values: np.ndarray, rows: np.ndarray, slot: int) -> np.ndarray:
        child = self.children[rows, slot]
        return np.where(child >= 0, values[np.maximum(child, 0)], 0.0).sum(axis=1)

    def child_count(self, flags: np.ndarray, rows: np.ndarray, slot: int) -> np.ndarray:
        child = self.children[rows, slot]
        return np.where(child >= 0, flags[np.maximum(child, 0)], False).sum(axis=1)


def progress_inputs(run: Run, rows: np.ndarray, state: dict, slot: int) -> np.ndarray:
    """`partition_progress_features` for the blocks `rows` in the search state `state`."""
    out = np.zeros((len(rows), PROGRESS), dtype=np.int32)
    area = run.area[rows].astype(np.uint64)
    rdmult = run.rdmult[rows].astype(np.uint64)
    has_none = state["has_none"]
    none_cost = np.where(has_none, state["none_cost"], 0).astype(np.uint64)
    raw = run.none_raw[rows]
    out[:, 0] = has_none
    out[:, 1] = np.where(has_none, log2_q4(((none_cost // area) * np.uint64(8192)) // rdmult), 0)
    out[:, 2] = has_none & (raw[:, 0] != 0)
    out[:, 3] = np.where(has_none, log2_q4((raw[:, 1].astype(np.uint64) * np.uint64(256)) // area), 0)
    out[:, 4] = has_none & (raw[:, 2] != 0)
    out[:, 5] = has_none & (raw[:, 3] != 0)
    for i in range(4):
        sse = raw[:, 4 + i].astype(np.uint64) * np.uint64(64)
        out[:, 6 + i] = np.where(has_none, log2_q4(sse // area), 0)
    out[:, 10] = state["splits_tried"]
    best = state["best"]
    split = best > 0
    best_cost = np.where(split, state["best_cost"], 0).astype(np.uint64)
    out[:, 11] = split
    gap = log2_q4(best_cost) - log2_q4(none_cost)
    out[:, 12] = np.where(split & has_none, np.clip(gap, -128, 128), 0)
    for s in (1, 2, 3):
        out[:, 12 + s] = best == s
    out[:, 16] = np.where(split, state["best_children_split"], 0)
    out[:, 17 + slot] = 1
    return out


def empty_state(count: int) -> dict:
    return {
        "has_none": np.zeros(count, dtype=bool),
        "none_cost": np.zeros(count),
        "splits_tried": np.zeros(count, dtype=np.int32),
        "best": np.full(count, -1, dtype=np.int64),
        "best_cost": np.full(count, np.inf),
        "best_children_split": np.zeros(count, dtype=np.int32),
    }


# before[slot][other]: whether the search tries `other` before `slot`.
before = np.array([[ORDER.index(other) < ORDER.index(slot) for other in range(SLOTS)] for slot in range(SLOTS)])


class Replay:
    """One pass over a run's trees under a policy.

    `score(inputs)` returns the model's scores; None replays the preset's search, which tries
    every candidate except after a NONE the preset stops at (`stops=False` tries those too,
    as the recording did). A partition
    is tried when its score reaches `threshold`; `explore` flips that decision at random with
    the given probability (and, without a model, is the probability of dropping a partition),
    which is how the training states are produced. With `samples` the pass collects one
    training sample per decision.
    """

    def __init__(self, run: Run, score=None, threshold: float = 0.0, explore: float = 0.0,
                 rng=None, samples: bool = False, stops: bool = True) -> None:  # fmt: skip
        self.run = run
        count = run.count
        self.cost = np.full(count, np.inf)
        self.winner = np.full(count, -1, dtype=np.int64)
        self.tried = np.zeros((count, SLOTS), dtype=bool)
        # The blocks of each tried partition that its search reaches before the cost so far
        # passes the best partition before it.
        self.searched = np.zeros((count, SLOTS, 4), dtype=bool)
        # Search time of the blocks under each block, shared descendants counted once at most.
        self.subtree_time = np.zeros(count)
        self.inputs: list[np.ndarray] = []
        self.regret: list[np.ndarray] = []
        self.work: list[np.ndarray] = []
        self.rows: list[np.ndarray] = []
        # The subtree times of the preset's search, which the recorded times belong to.
        self.reference = run.preset_subtree_time() if samples else None
        for rows in run.by_area:
            self.decide(rows, score, threshold, explore, rng, samples, stops)

    def decide(self, rows, score, threshold, explore, rng, samples, stops) -> None:
        run = self.run
        state = empty_state(len(rows))
        # What each partition costs here with the subtrees this pass left below.
        costs = np.full((len(rows), SLOTS), np.inf)
        work = np.zeros((len(rows), SLOTS))
        # How much of the recorded search under each partition this pass still does.
        share = np.ones((len(rows), SLOTS))
        for slot in ORDER:
            if slot == 0:
                costs[:, 0] = run.cost[rows, 0]
                work[:, 0] = run.time[rows]
            else:
                below = self.run.child_sum(self.cost - run.best, rows, slot)
                costs[:, slot] = run.cost[rows, slot] + np.nan_to_num(below, nan=np.inf)
                work[:, slot] = run.child_sum(self.subtree_time, rows, slot)
                if self.reference is not None:
                    full = run.child_sum(self.reference, rows, slot)
                    share[:, slot] = np.where(full > 0, work[:, slot] / np.maximum(full, 1e-9), 1.0)
        present = run.candidate[rows]
        decides = run.decides[rows] & (present.sum(axis=1) > 1)
        tried = np.zeros((len(rows), SLOTS), dtype=bool)
        for slot in ORDER:
            active = present[:, slot]
            if stops and slot != 0:
                active = active & ~(run.stops[rows] & tried[:, 0])
            keep = active.copy()
            asked = active & decides
            if np.any(asked):
                at = np.flatnonzero(asked)
                sub = {k: v[at] for k, v in state.items()}
                inputs = np.concatenate(
                    [run.static[rows[at]], progress_inputs(run, rows[at], sub, slot)], axis=1
                )
                if score is not None:
                    keep[at] = score(inputs) >= threshold
                    if explore > 0:
                        keep[at] ^= rng.random(len(at)) < explore
                elif explore > 0:
                    keep[at] = rng.random(len(at)) >= explore
                if samples:
                    others = np.where(present[at], costs[at], np.inf)
                    others[:, slot] = np.inf
                    cheapest = others.min(axis=1)
                    mine = costs[at, slot]
                    usable = np.isfinite(cheapest)
                    regret = np.where(np.isfinite(mine), np.maximum(cheapest - mine, 0.0), 0.0)
                    self.inputs.append(inputs[usable])
                    self.regret.append((regret * run.bits[rows[at]])[usable] / run.cost_unit)
                    # The recorded time counts what the partitions before left to search;
                    # the bound of the best so far holds when all of them were tried.
                    after_all = np.all(tried[at] | ~present[at] | ~before[slot], axis=1)
                    recorded = np.where(
                        after_all, run.bounded_time[rows[at], slot], run.slot_time[rows[at], slot]
                    )
                    self.work.append((recorded * share[at, slot])[usable] / run.time_unit)
                    self.rows.append(rows[at][usable])
            self.reach(rows, state, costs, keep, slot)
            self.apply(rows, state, costs, tried, keep, slot)
        # The search tries what it passed over when nothing else can be coded.
        for slot in ORDER:
            stuck = ~np.isfinite(state["best_cost"]) & present[:, slot] & ~tried[:, slot]
            if np.any(stuck):
                self.apply(rows, state, costs, tried, stuck, slot)
        self.cost[rows] = state["best_cost"]
        self.winner[rows] = state["best"]
        self.tried[rows] = tried
        splits = np.where(tried[:, 1:], work[:, 1:], 0.0).max(axis=1)
        self.subtree_time[rows] = np.where(tried[:, 0], work[:, 0], 0.0) + splits

    def reach(self, rows, state, costs, keep, slot) -> None:
        """Marks the blocks of partition `slot` the bounded search gets to."""
        if slot == 0:
            return
        run = self.run
        child = run.children[rows, slot]
        exists = child >= 0
        at = np.maximum(child, 0)
        recorded = np.where(exists, run.best[at], 0.0).sum(axis=1)
        running = np.nan_to_num(run.cost[rows, slot] - recorded, nan=0.0, posinf=0.0)
        going = keep.copy()
        for k in range(4):
            going &= running < state["best_cost"]
            self.searched[rows, slot, k] = going & exists[:, k]
            running = running + np.where(exists[:, k], self.cost[at[:, k]], 0.0)
            going &= np.isfinite(running)

    def apply(self, rows, state, costs, tried, keep, slot) -> None:
        tried[:, slot] |= keep
        cost = costs[:, slot]
        feasible = keep & np.isfinite(cost)
        if slot == 0:
            state["has_none"] |= feasible
            state["none_cost"] = np.where(feasible, cost, state["none_cost"])
        else:
            state["splits_tried"] += keep
        better = feasible & (cost < state["best_cost"])
        state["best"] = np.where(better, slot, state["best"])
        state["best_cost"] = np.where(better, cost, state["best_cost"])
        if slot != 0:
            split_again = self.run.child_count(self.winner > 0, rows, slot)
            state["best_children_split"] = np.where(better, split_again, state["best_children_split"])
        else:
            state["best_children_split"] = np.where(better, 0, state["best_children_split"])

    def reached(self) -> np.ndarray:
        run = self.run
        reached = run.roots.copy()
        for rows in reversed(run.by_area):
            rows = rows[reached[rows]]
            for slot in (1, 2, 3):
                child = run.children[rows, slot][self.searched[rows, slot]]
                reached[child] = True
        return reached

    def totals(self, pictures: np.ndarray) -> tuple[float, float]:
        """Cost of the coded trees and the search time of the blocks reached, over the
        superblocks of `pictures` (a mask over rows)."""
        run = self.run
        reached = self.reached() & pictures
        work = float(np.sum(run.time[reached & self.tried[:, 0]]))
        return float(np.sum((self.cost * run.bits)[run.roots & pictures])), work


def load_runs(directory: pathlib.Path, validation: bool | None, limit: int = 0) -> list[Run]:
    runs = []
    # The .json is written when a run has finished.
    for done in sorted(directory.glob("*.json")):
        info = json.loads(done.read_text(encoding="utf-8"))
        if validation is None or info["validation"] == validation:
            runs.append(Run(done.with_suffix(".partition.bin")))
        if limit and len(runs) >= limit:
            break
    if not runs:
        raise SystemExit(f"no label runs under {directory}")
    return runs


def command_check(args) -> int:
    failed = 0
    for run in load_runs(args.labels, None):
        # The inputs the encoder wrote before the last candidate, against this file's.
        exhaustive = Replay(run, stops=False)
        rows = np.flatnonzero(run.last_slot >= 0)
        mismatches = 0
        for slot in range(SLOTS):
            at = rows[run.last_slot[rows] == slot]
            if len(at) == 0:
                continue
            state = empty_state(len(at))
            costs = run.cost[at]
            tried = np.zeros((len(at), SLOTS), dtype=bool)
            for earlier in ORDER:
                if earlier == slot:
                    break
                exhaustive.apply(at, state, costs, tried, run.candidate[at, earlier], earlier)
            mine = progress_inputs(run, at, state, slot)
            mismatches += int(np.sum(np.any(mine != run.last[at], axis=1)))
        drift = np.abs(exhaustive.cost[run.roots] - run.best[run.roots]).max()
        line = (
            f"{run.name}: {run.count} rows, {int(run.roots.sum())} superblocks, "
            f"{run.missing} missing blocks, {mismatches} progress mismatches, replay drift {drift:.0f}"
        )
        print(line)
        failed += run.missing + mismatches + int(drift != 0)
    return 1 if failed else 0


def collect(runs: list[Run], inter: bool, score, threshold: float, explore: float, seed: int):
    rng = np.random.default_rng(seed)
    inputs, regret, work = [], [], []
    for run in runs:
        replay = Replay(run, score, threshold, explore, rng, samples=True)
        for x, r, w, rows in zip(replay.inputs, replay.regret, replay.work, replay.rows):
            keep = run.inter[rows] == inter
            inputs.append(x[keep])
            regret.append(r[keep])
            work.append(w[keep])
    return np.concatenate(inputs), np.concatenate(regret), np.concatenate(work)


def float_score(model: dict):
    """The model's scores from integer inputs, in NumPy."""
    layers = [(model[f"w{i}"], model[f"b{i}"]) for i in range(int(model["layers"]))]

    def score(inputs: np.ndarray) -> np.ndarray:
        x = (inputs.astype(np.float32) - model["mean"]) / model["std"]
        for i, (w, b) in enumerate(layers):
            x = x @ w.T + b
            if i + 1 < len(layers):
                x = np.maximum(x, 0.0)
        return x[:, 0]

    return score


def fit(inputs, regret, work, hidden: tuple[int, ...], epochs: int, seed: int, warm: dict | None):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    mean = inputs.mean(axis=0).astype(np.float32)
    std = np.maximum(inputs.std(axis=0), 1e-3).astype(np.float32)
    if warm is not None:
        mean, std = warm["mean"], warm["std"]
    x = torch.from_numpy((inputs.astype(np.float32) - mean) / std)
    # A regret far in the tail would own the gradient; the cap keeps its sign and its order.
    cap = float(np.quantile(regret[regret > 0], 0.999)) if np.any(regret > 0) else 1.0
    scale = float(np.mean(work)) + 1e-9
    r = torch.from_numpy((np.minimum(regret, cap) / scale).astype(np.float32))
    w = torch.from_numpy((work / scale).astype(np.float32))
    sizes = [inputs.shape[1], *hidden, 1]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i + 2 < len(sizes):
            layers.append(torch.nn.ReLU())
    net = torch.nn.Sequential(*layers)
    if warm is not None:
        linear = [m for m in net if isinstance(m, torch.nn.Linear)]
        for i, m in enumerate(linear):
            m.weight.data = torch.from_numpy(warm[f"w{i}"].copy())
            m.bias.data = torch.from_numpy(warm[f"b{i}"].copy())
    else:
        # Start at the score of a constant model, ln(E[r] / E[w]).
        net[-1].bias.data.fill_(float(np.log((r.mean() + 1e-9) / (w.mean() + 1e-9))))
    batch = 16384
    steps = epochs * max(1, len(x) // batch)
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=4e-3, total_steps=steps)
    softplus = torch.nn.functional.softplus
    generator = torch.Generator().manual_seed(seed)
    for step in range(steps):
        pick = torch.randint(0, len(x), (batch,), generator=generator)
        s = net(x[pick])[:, 0]
        loss = (r[pick] * softplus(-s) + w[pick] * softplus(s)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % max(1, steps // 10) == 0:
            print(f"  step {step}/{steps} loss {loss.item():.5f}", flush=True)
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    model = {"mean": mean, "std": std, "layers": np.int64(len(linear))}
    for i, m in enumerate(linear):
        model[f"w{i}"] = m.weight.detach().numpy().astype(np.float32)
        model[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    return model


def weighted_loss(model: dict, inputs, regret, work) -> float:
    s = float_score(model)(inputs).astype(np.float64)
    scale = float(np.mean(work)) + 1e-9
    return float(np.mean((regret * np.logaddexp(0, -s) + work * np.logaddexp(0, s)) / scale))


def curve(runs: list[Run], inter: bool, score, thresholds=THRESHOLDS) -> list[tuple]:
    preset = np.sum([Replay(run).totals(run.inter == inter) for run in runs], axis=0)
    points = []
    for threshold in thresholds:
        totals = [Replay(run, score, threshold).totals(run.inter == inter) for run in runs]
        cost, work = np.sum(totals, axis=0)
        points.append((threshold, 100 * (cost / preset[0] - 1), 100 * work / preset[1]))
    return points


def print_curve(title: str, points: list[tuple]) -> None:
    print(title)
    print("  threshold  regret %  work %")
    for threshold, regret, work in points:
        print(f"  {threshold:9.1f}  {regret:8.3f}  {work:6.1f}")


def command_train(args) -> int:
    inter = args.pictures == "inter"
    runs = load_runs(args.labels, False)
    held = load_runs(args.labels, True)
    warm = dict(np.load(args.rollout)) if args.rollout else None
    score = float_score(warm) if warm else None
    explore = 0.1 if warm else 0.25
    print(f"{len(runs)} training runs, {len(held)} validation runs, {args.pictures} pictures")
    inputs, regret, work = [], [], []
    for seed in range(args.passes):
        x, r, w = collect(runs, inter, score, args.rollout_threshold, explore, seed)
        inputs.append(x), regret.append(r), work.append(w)
        if warm:
            # The states of the recorded search stay in the fit, so that the model keeps
            # its answers where the rollout model rarely goes.
            x, r, w = collect(runs, inter, None, 0.0, 0.25, 1000 + seed)
            inputs.append(x), regret.append(r), work.append(w)
    inputs, regret, work = np.concatenate(inputs), np.concatenate(regret), np.concatenate(work)
    print(f"{len(inputs)} samples, {100 * np.mean(regret > 0):.1f}% with regret")
    hidden = tuple(int(n) for n in args.hidden.split(","))
    model = fit(inputs, regret, work, hidden, args.epochs, args.seed, warm if args.warm else None)
    held_x, held_r, held_w = collect(held, inter, score, args.rollout_threshold, explore, 99)
    print(f"loss: fit {weighted_loss(model, inputs, regret, work):.5f}, "
          f"validation {weighted_loss(model, held_x, held_r, held_w):.5f}")  # fmt: skip
    np.savez(args.out, **model)
    print_curve("validation clips, tree replay:", curve(held, inter, float_score(model)))
    return 0


def command_curve(args) -> int:
    inter = args.pictures == "inter"
    runs = load_runs(args.labels, None if args.all_clips else True)
    model = dict(np.load(args.model))
    print_curve(f"{args.pictures} pictures, {len(runs)} runs:", curve(runs, inter, float_score(model)))
    if args.per_clip:
        for run in runs:
            print_curve(run.name, curve([run], inter, float_score(model), THRESHOLDS[2:9:2]))
    return 0


DIGEST_HEADER = """#pragma once

#include <cstdint>

// Written by `tools/train/partition.py export`: FNV-1a (`embedded_digest`, Nn/avm_models.hpp)
// over the model files in the order of `SearchModel`.

namespace nyav2 {{

inline constexpr uint64_t search_models_digest = 0x{digest:016X};

}} // namespace nyav2
"""


def write_digest(models: pathlib.Path) -> None:
    """A compiler cache that does not follow #embed sees this header change with the files."""
    digest = 0xCBF29CE484222325
    for name in SEARCH_MODELS:
        path = models / f"{name}.nynn"
        for byte in path.read_bytes() if path.exists() else b"":
            digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    (models / "search_models_digest.hpp").write_text(DIGEST_HEADER.format(digest=digest), encoding="utf-8")


def command_export(args) -> int:
    import nn_export

    model = dict(np.load(args.model))
    count = int(model["layers"])
    desc = {
        "feature_set": FEATURE_SET,
        "features": [
            {"kind": "value", "scale": float(1 / s), "offset": float(-m / s)}
            for m, s in zip(model["mean"], model["std"])
        ],
        "outputs": 1,
        "layers": [
            {
                "type": "dense",
                "units": int(model[f"w{i}"].shape[0]),
                "weights": f"w{i}",
                "bias": f"b{i}",
                "activation": "relu" if i + 1 < count else "none",
            }
            for i in range(count)
        ],
    }
    weights = {k: v for k, v in model.items() if k[0] in "wb"}
    runs = load_runs(args.labels, None, limit=12)
    inter = args.name.endswith("inter")
    inputs = collect(runs, inter, None, 0.0, 0.25, 7)[0]
    rng = np.random.default_rng(1)
    calibration = inputs[rng.choice(len(inputs), min(len(inputs), 50000), replace=False)]
    bit_depth = np.full(len(calibration), 10)
    data = nn_export.integer_model_bytes(
        desc, weights, {"features": calibration.astype(np.int64), "patch": None, "bit_depth": bit_depth}
    )
    target = args.models / f"{args.name}.nynn"
    target.write_bytes(data)
    write_digest(args.models)
    parsed = nn_export.parse_model(data)
    integer = nn_export.run_integer(parsed, calibration.astype(np.int64), None, bit_depth)
    integer = np.asarray(integer, dtype=np.float64).reshape(len(calibration), -1)[:, 0]
    integer /= 2.0 ** parsed["frac_bits"]
    reference = float_score(model)(calibration)
    error = np.abs(integer - reference)
    parameters = sum(v.size for v in weights.values())
    print(f"wrote {target}: {len(data)} bytes, {parameters} parameters, "
          f"{parsed['frac_bits']} fractional score bits")  # fmt: skip
    print(f"integer against float scores: mean |error| {error.mean():.4f}, max {error.max():.4f}, "
          f"score range {reference.min():.2f} to {reference.max():.2f}")  # fmt: skip
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("labels", type=pathlib.Path)
    p = sub.add_parser("train")
    p.add_argument("labels", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--pictures", choices=("intra", "inter"), default="inter")
    p.add_argument("--hidden", default="32,16")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--passes", type=int, default=2, help="replays of the trees to draw states from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rollout", type=pathlib.Path, help="draw the states under this model")
    p.add_argument("--rollout-threshold", type=float, default=-3.0)
    p.add_argument("--warm", action="store_true", help="start from the rollout model's weights")
    p = sub.add_parser("curve")
    p.add_argument("labels", type=pathlib.Path)
    p.add_argument("model", type=pathlib.Path)
    p.add_argument("--pictures", choices=("intra", "inter"), default="inter")
    p.add_argument("--all-clips", action="store_true")
    p.add_argument("--per-clip", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("model", type=pathlib.Path)
    p.add_argument("labels", type=pathlib.Path)
    p.add_argument("name", choices=SEARCH_MODELS)
    p.add_argument("--models", type=pathlib.Path, default=ROOT / "Source/Lib/Nn/models")
    args = parser.parse_args()
    commands = {"check": command_check, "train": command_train, "curve": command_curve, "export": command_export}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
