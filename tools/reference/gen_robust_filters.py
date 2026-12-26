"""Write tests/data_robust_filters.json: the shared values of the robust updates and of the estimation of the noise.

Usage:  python gen_robust_filters.py <NuGApy/tests/cross_language/reference-values.json> <output.json>
"""
import json
import sys

reference = json.load(open(sys.argv[1], encoding="utf-8"))
cases = [{"name": name, "in": reference[key]["Inputs"], "out": reference[key]["Outputs"]}
         for name, key in (("robust", "filter-robust"), ("noise", "noise-estimation"))]
json.dump(cases, open(sys.argv[2], "w", encoding="utf-8"), separators=(",", ":"))
