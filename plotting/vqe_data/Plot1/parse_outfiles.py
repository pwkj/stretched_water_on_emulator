"""Extract Std(H) per distance from the shot-noise VQE .out files."""
import re

_STD_LINE = re.compile(r"^-+\s*\d+\s*\|.*\|\s*([-+0-9.eE]+)\s*$")
_DIST_LINE = re.compile(r"^distance\s+(\S+)")
_INFO_LINE = "#### INFO FOR EACH RUN ####"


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