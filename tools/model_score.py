#!/usr/bin/env python3
"""Offline scoring of the embedded decision models against the search.

    tools/model_score.py run OUT_DIR [--exhaustive none] [--qps 105,125,145,165] [--frames 5] ...
    tools/model_score.py report OUT_DIR [OUT_DIR ...] [--baseline preset] [--markdown FILE]

`run` encodes every clip at every qp with `nyav2-model-score` (tools/decision_model_score.cpp).
With --exhaustive none the encode is the preset's own and every superblock is scored: a rule is
measured on what the preset still searches. With a list of kinds (partition, luma, tx) or all,
a few sampled superblocks of each picture search those kinds exhaustively, and a rule is
measured against the best choice there is. Each job holds one physical core (tools/cores.py),
or with --background runs at a low priority beside whatever holds the cores, and writes
OUT_DIR/<clip>-qp<qp>.tsv, and with --features the model inputs it recorded as
OUT_DIR/<clip>-qp<qp>.svnt for `tools/nn_export.py avm-models --recorded`.

`report` sums the rows of one or more runs of one preset and prints, per decision kind,
baseline and rule: how often the rule kept the candidate the search chose (`kept choice`), the
share of the candidates the search tried that it leaves (`searched`; for partitions also
weighted by the block's samples, `samples searched`), and the cost of its misses as a share of
the cost of the sampled superblocks (`cost`), which is an estimate of the rate-distortion loss
of wiring the rule in. The cost counts only the decisions the coded tree took, since a miss
elsewhere changes nothing that is coded. The search cuts a candidate that costs as much as the
best so far and logs no cost for it, so a miss has a known cost only when the cheapest
candidate the rule kept is certain (`misses costed`): where at least half do, they are scaled
up to all the misses, and otherwise the known part is printed as a lower bound (`>`).
`samples searched` counts a dropped partition once, not the search of the blocks under it. For
the rules that stop after PARTITION_NONE, `search saved` is the share of all transform type
candidates the search tried that lie in blocks it no longer reaches when the rule stops at its
blocks.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cores  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUMS = (
    "decisions",
    "applied",
    "candidates",
    "listed",
    "kept",
    "hits",
    "miss_known",
    "miss_unknown",
    "delta",
    "chosen_cost",
    "final_weight",
    "final_miss",
    "final_miss_known",
    "final_delta",
)


def score_command(arguments, clip: pathlib.Path, qp: int, stem: str) -> list[str]:
    out = pathlib.Path(arguments.out)
    command = [
        str(pathlib.Path(arguments.build) / "tools/nyav2-model-score"),
        "--report",
        str(out / f"{stem}.tsv"),
        "--label",
        clip.stem,
        "--exhaustive",
        arguments.exhaustive,
        "--intra-superblocks",
        str(arguments.intra_superblocks),
        "--inter-superblocks",
        str(arguments.inter_superblocks),
        "--pictures-per-mille",
        str(arguments.pictures_per_mille),
        "--sample-seed",
        str(arguments.seed),
        "-i",
        str(clip),
        "--preset",
        str(arguments.preset),
        "--qp",
        str(qp),
        "--frames",
        str(arguments.frames),
    ]
    if arguments.features:
        command += ["--features-out", str(out / f"{stem}.svnt")]
    return command


def run_job(arguments, clip: pathlib.Path, qp: int) -> str:
    stem = f"{clip.stem}-qp{qp}"
    command = score_command(arguments, clip, qp, stem)
    if arguments.background:
        # Scores do not depend on timing: at a low priority a job yields to the timed runs.
        # The times per call it reports are then meaningless.
        done = subprocess.run(["nice", "-n", "10", *command], capture_output=True, text=True, check=False)
    else:
        with cores.core_claim(label=f"model_score {arguments.exhaustive} {stem}") as core:
            pinned = ["taskset", "-c", str(core.threads[0]), *command]
            done = subprocess.run(pinned, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{stem}: {done.stderr.strip()}")
    return f"{stem}: {done.stdout.strip()}"


def command_run(arguments) -> int:
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = sorted(pathlib.Path(arguments.sources).glob("*.y4m"))
    if arguments.clips:
        clips = [c for c in clips if any(name in c.name for name in arguments.clips.split(","))]
    if not clips:
        print(f"no clips under {arguments.sources}", file=sys.stderr)
        return 1
    jobs = [(clip, int(qp)) for clip in clips for qp in arguments.qps.split(",")]
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(arguments.jobs) as pool:
        futures = [pool.submit(run_job, arguments, clip, qp) for clip, qp in jobs]
        for future in concurrent.futures.as_completed(futures):
            try:
                print(future.result(), flush=True)
            except RuntimeError as error:
                failed += 1
                print(error, file=sys.stderr, flush=True)
    return 1 if failed else 0


def size_area(size: str) -> tuple[int, int]:
    width, height = (int(v) for v in size.split("x"))
    return (width * height, width)


class Scores:
    """The rows of some runs, summed by any subset of their columns."""

    def __init__(self, directories: list[str]) -> None:
        self.rows = []
        self.superblock_cost = collections.Counter()
        self.superblocks = collections.Counter()
        self.totals = collections.Counter()
        self.nested = collections.Counter()
        self.nested_all = collections.Counter()
        for directory in directories:
            for path in sorted(pathlib.Path(directory).glob("*.tsv")):
                with open(path, encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        if row["row"] == "rule":
                            self.rows.append(row)
                        elif row["row"] == "nested":
                            rule = (row["baseline"], row["class"], row["rule"])
                            self.nested[rule] += int(row["decisions"])
                            self.nested_all[rule] += int(row["applied"])
                        elif row["row"] == "superblocks":
                            self.superblock_cost[row["qp"]] += float(row["delta"])
                            self.superblocks[row["qp"]] += int(row["decisions"])
                        else:
                            self.totals[(row["row"], row["kind"])] += int(row["decisions"])
                            self.totals[(row["row"] + "_sum", row["kind"])] += float(row["delta"])

    def table(self, kind: str, by: tuple[str, ...], where=lambda row: True) -> dict:
        out: dict = collections.defaultdict(collections.Counter)
        for row in self.rows:
            if row["kind"] != kind or not where(row):
                continue
            entry = out[tuple(row[column] for column in by)]
            for column in SUMS:
                entry[column] += float(row[column])
        return out

    def cost(self, qps) -> float:
        return sum(self.superblock_cost[qp] for qp in qps)


def cells(entry, superblock_cost: float) -> list[str]:
    """kept choice, searched, cost of the misses, share of the decisions the rule acted on."""
    decisions = max(entry["decisions"], 1.0)
    misses = entry["miss_known"] + entry["miss_unknown"]
    known = entry["final_miss_known"]
    if superblock_cost <= 0:
        cost = "n/a"
    elif entry["final_miss"] <= 0:
        cost = "0"
    elif known >= 0.5 * entry["final_miss"]:
        # The misses on the coded tree, each at the mean cost of those with a known cost.
        estimate = entry["final_delta"] / known * entry["final_miss"]
        cost = f"{100.0 * estimate / superblock_cost:.3f}%"
    else:
        # Too few of them have a known cost to scale up: what is known is a lower bound.
        cost = f">{100.0 * entry['final_delta'] / superblock_cost:.3f}%"
    return [
        f"{100.0 * entry['hits'] / decisions:.1f}%",
        f"{100.0 * entry['kept'] / max(entry['candidates'], 1.0):.1f}%",
        cost,
        f"{100.0 * entry['applied'] / decisions:.0f}%",
        f"{100.0 * known / entry['final_miss']:.0f}%" if entry["final_miss"] > 0 else "",
    ]


HEAD = ["kept choice", "searched", "cost", "acts on", "misses costed"]
KINDS = ("tx", "luma", "partition")


def markdown(title: str, head: list[str], rows: list[list[str]]) -> str:
    lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def rule_order(scores: Scores, kind: str) -> list[str]:
    seen: dict[str, None] = {}
    for row in scores.rows:
        if row["kind"] == kind:
            seen.setdefault(row["rule"])
    return list(seen)


def command_report(arguments) -> int:
    scores = Scores(arguments.out)
    if arguments.max_side:
        scores.rows = [
            row for row in scores.rows if max(int(v) for v in row["size"].split("x")) <= arguments.max_side
        ]
    all_rows = scores.rows
    qps = sorted(scores.superblocks, key=int)
    everything = scores.cost(qps)
    parts = [
        "Sampled superblocks: "
        + ", ".join(f"{scores.superblocks[qp]} at qp {qp}" for qp in qps)
        + ".\n"
    ]
    kinds = sorted(
        {
            (row["kind"], row["baseline"])
            for row in scores.rows
            if arguments.baseline in ("all", row["baseline"])
        },
        key=lambda k: KINDS.index(k[0]),
    )
    for kind, baseline in kinds:
        scores.rows = [row for row in all_rows if row["baseline"] == baseline]
        rules = rule_order(scores, kind)
        classes = sorted({row["class"] for row in scores.rows if row["kind"] == kind})
        decisions = scores.table(kind, ("class",), lambda row, first=rules[0]: row["rule"] == first)
        name = f"{kind} against the {baseline} search"
        for cls in classes:
            count = int(decisions[(cls,)]["decisions"])
            mean = decisions[(cls,)]["candidates"] / max(count, 1)
            by_rule = scores.table(kind, ("rule",), lambda row, c=cls: row["class"] == c)
            head = ["rule", *HEAD]
            rows = [[rule, *cells(by_rule[(rule,)], everything)] for rule in rules]
            if kind == "partition":
                # A partition of a large block is more work than one of a small block.
                by_size = scores.table(kind, ("rule", "size"), lambda row, c=cls: row["class"] == c)
                head.insert(3, "samples searched")
                for row in rows:
                    kept = sum(size_area(s)[0] * e["kept"] for (r, s), e in by_size.items() if r == row[0])
                    tried = sum(
                        size_area(s)[0] * e["candidates"] for (r, s), e in by_size.items() if r == row[0]
                    )
                    row.insert(3, f"{100.0 * kept / max(tried, 1.0):.1f}%")
                    under = (baseline, cls, row[0])
                    if under in scores.nested:
                        share = scores.nested[under] / max(scores.nested_all[under], 1)
                        row.append(f"{100.0 * share:.1f}%")
                    else:
                        row.append("")
                head.append("search saved")
            parts.append(
                markdown(f"{name}, {cls}: {count} decisions, {mean:.1f} candidates searched each", head, rows)
            )
        if arguments.summary:
            continue
        picked = [rule for rule in arguments.rules.split(",") if rule in rules]
        for cls in classes:
            by_size = scores.table(kind, ("size", "rule"), lambda row, c=cls: row["class"] == c)
            sizes = sorted({size for size, _ in by_size}, key=size_area)
            rows = []
            for size in sizes:
                for rule in picked:
                    entry = by_size[(size, rule)]
                    rows.append([size, rule, str(int(entry["decisions"])), *cells(entry, everything)])
            parts.append(markdown(f"{name}, {cls}, by size", ["size", "rule", "decisions", *HEAD], rows))
            by_qp = scores.table(kind, ("qp", "rule"), lambda row, c=cls: row["class"] == c)
            rows = []
            for qp in qps:
                for rule in picked:
                    entry = by_qp[(qp, rule)]
                    rows.append([qp, rule, str(int(entry["decisions"])), *cells(entry, scores.cost([qp]))])
            parts.append(markdown(f"{name}, {cls}, by qp", ["qp", "rule", "decisions", *HEAD], rows))
    lines = []
    for kind in KINDS:
        calls = scores.totals[("inference_ns", kind)]
        if calls:
            feature = scores.totals[("feature_ns_sum", kind)] / calls
            inference = scores.totals[("inference_ns_sum", kind)] / calls
            lines.append([kind, str(calls), f"{feature:.0f}", f"{inference:.0f}"])
    parts.append(markdown("time per call in the scoring runs, ns", ["kind", "calls", "features", "inference"], lines))
    checks = ", ".join(
        f"{name} {kind} {scores.totals[(name, kind)]}"
        for name in ("joined", "unmatched_calls", "no_choice", "walk_failures")
        for kind in ("partition", "luma", "tx")
        if (name, kind) in scores.totals
    )
    parts.append(f"Join: {checks}.\n")
    text = "\n".join(parts)
    if arguments.markdown:
        pathlib.Path(arguments.markdown).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("out")
    run.add_argument("--build", default=str(ROOT / "build-timing"))
    run.add_argument("--sources", default=str(ROOT / "test/Sources"))
    run.add_argument("--clips", default="", help="comma-separated parts of clip names; all by default")
    run.add_argument("--qps", default="105,125,145,165")
    run.add_argument("--preset", type=int, default=6)
    run.add_argument("--frames", type=int, default=5)
    run.add_argument("--exhaustive", default="none")
    run.add_argument("--intra-superblocks", type=int, default=100000)
    run.add_argument("--inter-superblocks", type=int, default=100000)
    run.add_argument("--pictures-per-mille", type=int, default=1000)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--features", action="store_true")
    run.add_argument("--jobs", type=int, default=4)
    run.add_argument(
        "--background",
        action="store_true",
        help="run at a low priority without claiming cores; the times per call mean nothing then",
    )
    report = commands.add_parser("report")
    report.add_argument("out", nargs="+")
    report.add_argument("--markdown", default="")
    report.add_argument("--summary", action="store_true", help="the tables by rule only")
    report.add_argument("--baseline", default="all", choices=("all", "exhaustive", "preset"))
    report.add_argument(
        "--max-side",
        type=int,
        default=0,
        help="only blocks this wide and high at most: 16 leaves the transform sizes the networks cover",
    )
    report.add_argument(
        "--rules",
        default="preset_tx0,preset_tx1,preset_tx2,nn_dct_top1,nn_dct_top3,nn_dct_margin2,nn_margin2,"
        "avm_prune2,"
        "preset8,pred_top4,mlp5,mlp5_pred_top4,preset8_mlp5,"
        "preset8_list,preset10_list,post_none_only_0,post_none_only_1,post_none_only_2,"
        "post_drop_weaker_rect",
    )
    arguments = parser.parse_args()
    return command_run(arguments) if arguments.command == "run" else command_report(arguments)


if __name__ == "__main__":
    sys.exit(main())
