"""Certify an open set of profitable first steps from the original binary64 data."""
import csv
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parent


def calculate():
    prefix = "Revision_27_HiGHS_Pilot"
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["case", "variables", "minimum_absolute_reduced_cost",
                     "threshold_factor", "sufficient_radius_strict", "radius_as_fraction"])
    with ZipFile(ROOT / "pilots" / (prefix + ".zip")) as files:
        plan = json.loads(files.read(prefix + "/protocol.json"))
        balanced = sorted(name for name in plan["cases"] if name.startswith(("equal_", "unequal_")))
        if len(balanced) != 6:
            raise ValueError("Expected six balanced inputs")
        for name in balanced:
            data = files.read(f"{prefix}/inputs/{name}.npz")
            if hashlib.sha256(data).hexdigest() != plan["cases"][name]["sha256"]:
                raise ValueError(name)
            with np.load(io.BytesIO(data), allow_pickle=False) as lp:
                A, b, c, l, u = (lp[key] for key in "Abclu")
            if not (np.all(l == 0) and np.all(u == 1) and np.all((A == 1) | (A == 0))
                    and np.all(A.sum(axis=0) == 1) and np.array_equal(2*b, A.sum(axis=1))):
                raise ValueError("Expected half quotas with unit membership")
            k = [int(x) for x in A.sum(axis=1)]
            total = sum(F(float(x)) for x in c)
            square = sum(x*x for x in k)
            gaps = []
            for row, size in zip(A, k):
                threshold = size * total / square
                reduced = [F(float(x))-threshold for x in c[row == 1]]
                if 2 * sum(x > 0 for x in reduced) != size:
                    raise ValueError("The original affine vertex violates a quota")
                gaps.extend(abs(x) for x in reduced)
            # For any cost change of infinity norm e, the threshold in each
            # row moves by at most factor*e. A strictly smaller total movement
            # than the minimum absolute reduced cost preserves every sign.
            margin = min(gaps)
            factor = F(max(k)*len(c), square)
            radius = margin / (1 + factor)
            if not (margin > F(104,1000) and factor < F(1131,1000) and radius > F(49,1000)):
                raise ValueError("Insufficient radius on " + name)
            writer.writerow([name, len(c), *(format(float(x), ".12f")
                              for x in (margin, factor, radius)), str(radius)])
    return out.getvalue()


if __name__ == "__main__":
    print(calculate(), end="")
