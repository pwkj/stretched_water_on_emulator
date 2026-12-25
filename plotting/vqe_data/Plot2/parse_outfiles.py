"""Extract Std(H), shot totals, and circuit gate counts from shot-noise VQE logs."""
import re
from typing import NamedTuple

_STD_LINE = re.compile(r"^-+\s*\d+\s*\|.*\|\s*([-+0-9.eE]+)\s*$")
_DIST_LINE = re.compile(r"^distance\s+(\S+)")
_SHOTS_LINE = re.compile(r"^total_shots_used\s+\[([\d,\s]*)\]\s*$")
_GATE_LINE = re.compile(r"^### Total (one|two)-qubit gates ###\s+(\d+)\s*$")
_INFO_LINE = "#### INFO FOR EACH RUN ####"


class RunResources(NamedTuple):
    shots: int
    one_qubit_gates: int | None
    two_qubit_gates: int | None


def parse_outfile(path):
    """
    Return {distance: [std(H) values]} for one .out file.

    Each '#### INFO FOR EACH RUN ####' block (followed by 'distance X') closes one
    VQE run at one distance. The std(H) values of that block are all the
    'Std(H)' entries printed since the previous INFO block.
    """
    result = {}
    current = []        # std(H) values collected since the last INFO block
    block_std = None    # std(H) values of the INFO block we are currently inside
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() == _INFO_LINE:
                block_std, current = current, []
                continue
            m = _STD_LINE.match(line)
            if m:
                current.append(float(m.group(1)))
                continue
            m = _DIST_LINE.match(line)
            if m and block_std is not None:
                result[float(m.group(1))] = block_std
                block_std = None
    return result


def parse_total_shots(path):
    """Return the sum of the logged shot counts at each distance in one file."""
    return {dist: resources.shots for dist, resources in parse_run_resources(path).items()}


def parse_run_resources(path):
    """Join the gate counts before each run summary with its distance and shot total."""
    results = {}
    gate_counts = {}
    summary_gates = {}
    distance = None
    with open(path) as f:
        for line in f:
            if match := _GATE_LINE.match(line):
                gate_counts[match.group(1)] = int(match.group(2))
            elif line.strip() == _INFO_LINE:
                summary_gates, gate_counts = gate_counts, {}
                distance = None
            elif match := _DIST_LINE.match(line):
                distance = float(match.group(1))
            elif distance is not None and (match := _SHOTS_LINE.match(line)):
                counts = match.group(1).split(",")
                results[distance] = RunResources(
                    sum(int(count) for count in counts if count.strip()),
                    summary_gates.get("one"),
                    summary_gates.get("two"),
                )
                distance = None
    return results


def parse_many(paths):
    """
    Combine several .out files (e.g. run1, run2, run3).
    Returns {distance: [std(H) from every INFO block of every file]}.
    """
    combined = {}
    for p in paths:
        for dist, vals in parse_outfile(p).items():
            combined.setdefault(dist, []).extend(vals)
    return combined
