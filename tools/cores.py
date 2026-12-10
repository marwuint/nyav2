#!/usr/bin/env python3
"""Machine-wide claims on physical CPU cores, so that benchmark jobs never share one.

    tools/cores.py status          cores, their claim holders and the claimable count
    tools/cores.py selftest

A benchmark job takes a whole physical core: both SMT threads of it, so a timed encode never
runs beside another job on a sibling thread. The claim is an exclusive `flock` on one file per
core (as `gpu_slot` in `tools/metrics.py` does for GPU slots), so the kernel frees it when the
process ends, however it ends. Every driver that honours the claims, from any agent's checkout,
shares the lock directory.

Cores come from the topology under /sys/devices/system/cpu, not from a constant. `AV2_BENCH_CORES`
sets how many cores `auto` may claim; by default a few are left for builds and tests
(`RESERVED_CORES`). `AV2_BENCH_LOCK_DIR` moves the lock directory.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

# Physical cores that `auto` leaves unclaimed by default, for builds and tests.
RESERVED_CORES = 3
LOCK_DIRECTORY = Path(
    os.environ.get(
        "AV2_BENCH_LOCK_DIR",
        Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir()), f"nyav2-cores-{os.getuid()}"),
    )
)
SYSFS = Path("/sys/devices/system/cpu")


@dataclass(frozen=True)
class Core:
    """One physical core: its hardware threads in ascending order."""

    threads: tuple[int, ...]

    @property
    def id(self) -> int:
        return self.threads[0]


def parse_cpu_list(text: str) -> tuple[int, ...]:
    """CPU numbers of a kernel list such as `0,16` or `4-7,20-23`."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        if part:
            low, _, high = part.partition("-")
            cpus.extend(range(int(low), int(high or low) + 1))
    return tuple(sorted(cpus))


def physical_cores(sysfs: Path = SYSFS, allowed: set[int] | None = None) -> list[Core]:
    """The machine's physical cores, in order of their lowest thread, from `thread_siblings_list`.

    Only threads in `allowed` (default: this process's affinity) count; a core with none left
    is not listed.
    """
    allowed = set(os.sched_getaffinity(0)) if allowed is None else allowed
    seen: set[tuple[int, ...]] = set()
    cores = []
    for path in sorted(sysfs.glob("cpu[0-9]*/topology/thread_siblings_list")):
        siblings = parse_cpu_list(path.read_text())
        if siblings in seen:
            continue
        seen.add(siblings)
        usable = tuple(c for c in siblings if c in allowed)
        if usable:
            cores.append(Core(usable))
    return sorted(cores, key=lambda core: core.id)


def claimable_count(total: int, environment: Mapping[str, str] | None = None) -> int:
    """How many cores `auto` may claim: `AV2_BENCH_CORES`, else all but `RESERVED_CORES`."""
    environment = os.environ if environment is None else environment
    if "AV2_BENCH_CORES" in environment:
        return max(1, min(total, int(environment["AV2_BENCH_CORES"])))
    return max(1, total - RESERVED_CORES)


class Claims:
    """The claim files of a set of cores."""

    def __init__(self, cores: list[Core] | None = None, directory: Path | None = None) -> None:
        self.cores = physical_cores() if cores is None else cores
        self.directory = LOCK_DIRECTORY if directory is None else directory
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def path(self, core: Core) -> Path:
        return self.directory / f"core{core.id}"

    def core_of(self, cpu: int) -> Core:
        for core in self.cores:
            if cpu in core.threads:
                return core
        raise ValueError(f"cpu {cpu} is not in the usable set {[c.threads for c in self.cores]}")

    def try_claim(self, core: Core, label: str = "") -> int | None:
        """Takes `core`'s claim; returns the open descriptor, or None while it is taken."""
        descriptor = os.open(self.path(core), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            return None
        # The holder is only for `status`; the lock is the claim.
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"{os.getpid()} {label or ' '.join(sys.argv)}\n".encode())
        return descriptor

    def holder(self, core: Core) -> str | None:
        """Who holds `core`, or None when it is free."""
        try:
            descriptor = os.open(self.path(core), os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            return None
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return os.read(descriptor, 4096).decode(errors="replace").strip() or "unknown"
            return None
        finally:
            os.close(descriptor)

    def claimable(self, count: int) -> list[Core]:
        """The first `count` cores: `auto` never reaches the highest ones."""
        return self.cores[:count]


@contextlib.contextmanager
def core_claim(
    cpu: int | None = None,
    claims: Claims | None = None,
    count: int | None = None,
    label: str = "",
    poll: float = 0.1,
) -> Iterator[Core]:
    """Holds one physical core; waits while it (for an explicit `cpu`) or every claimable core is taken.

    With `cpu`, that core is claimed whatever the claimable count says. Without, the lowest free
    core among the claimable ones. The core stays claimed until the block ends or the process
    does.
    """
    claims = Claims() if claims is None else claims
    if cpu is not None:
        candidates = [claims.core_of(cpu)]
    else:
        candidates = claims.claimable(claimable_count(len(claims.cores)) if count is None else count)
    announced = False
    while True:
        for core in candidates:
            descriptor = claims.try_claim(core, label)
            if descriptor is not None:
                try:
                    yield core
                finally:
                    os.close(descriptor)
                return
        if not announced:
            print(f"waiting for a free core among {[c.id for c in candidates]}", file=sys.stderr)
            announced = True
        time.sleep(poll)


def status() -> int:
    claims = Claims()
    count = claimable_count(len(claims.cores))
    print(f"{len(claims.cores)} physical cores, `auto` claims the first {count}")
    for index, core in enumerate(claims.cores):
        holder = claims.holder(core)
        auto = "auto" if index < count else "reserved"
        print(f"core {core.id:>3} threads {','.join(map(str, core.threads)):<8} {auto:<8} {holder or 'free'}")
    return 0


def hold(arguments: list[str]) -> int:
    """Test helper: claims a core of the topology under `sysfs`, prints `claimed <id>`, and sleeps until killed."""
    directory, cpu, sysfs = Path(arguments[0]), int(arguments[1]), Path(arguments[2])
    claims = Claims(physical_cores(sysfs, allowed=set(range(64))), directory)
    with core_claim(cpu, claims):
        print(f"claimed {cpu}", flush=True)
        signal.pause()
    return 0


def selftest() -> int:
    parse = parse_cpu_list
    assert parse("0,16\n") == (0, 16) and parse("4-7,20-21") == (4, 5, 6, 7, 20, 21)

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        sysfs = root / "sys"
        for cpu, siblings in {0: "0,2", 1: "1,3", 2: "0,2", 3: "1,3", 4: "4", 5: "5"}.items():
            topology = sysfs / f"cpu{cpu}/topology"
            topology.mkdir(parents=True)
            (topology / "thread_siblings_list").write_text(siblings + "\n")
        cores = physical_cores(sysfs, allowed={0, 1, 2, 3, 4, 5})
        assert [c.threads for c in cores] == [(0, 2), (1, 3), (4,), (5,)], cores
        assert [c.threads for c in physical_cores(sysfs, allowed={1, 2, 4})] == [(1,), (2,), (4,)]
        assert claimable_count(16, {}) == 16 - RESERVED_CORES
        assert claimable_count(2, {}) == 1
        assert claimable_count(16, {"AV2_BENCH_CORES": "5"}) == 5
        assert claimable_count(16, {"AV2_BENCH_CORES": "99"}) == 16

        claims = Claims(cores, root / "locks")
        # Auto claims take distinct cores, in order, then stop at the claimable count.
        with core_claim(None, claims, 2) as first, core_claim(None, claims, 2) as second:
            assert (first.id, second.id) == (0, 1)
            assert claims.holder(first) is not None and claims.holder(cores[2]) is None
            # Neither SMT sibling of a held core can be claimed, and an explicit claim waits.
            assert claims.try_claim(claims.core_of(2)) is None
            assert claims.try_claim(claims.core_of(3)) is None
            third = claims.try_claim(claims.core_of(4))
            assert third is not None
            os.close(third)
        assert claims.holder(first) is None

        # Two processes cannot claim one core, and a killed one frees it.
        process = subprocess.Popen(
            [sys.executable, __file__, "hold", str(root / "locks"), "3", str(sysfs)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert process.stdout.readline().strip() == "claimed 3"
            held = claims.core_of(1)
            assert claims.try_claim(held) is None
            assert str(process.pid) in (claims.holder(held) or "")
            assert claims.try_claim(claims.core_of(0)) is not None
            process.kill()
            process.wait()
            freed = claims.try_claim(held)
            assert freed is not None
            os.close(freed)
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
    print("selftest passed")
    return 0


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "status":
        return status()
    if command == "selftest":
        return selftest()
    if command == "hold" and len(sys.argv) == 5:
        return hold(sys.argv[2:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
