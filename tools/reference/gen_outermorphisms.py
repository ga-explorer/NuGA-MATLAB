"""Write tests/data_outermorphisms.json: the shared values of the outermorphisms, the projective maps and their fits.

Usage:  python gen_outermorphisms.py <NuGApy/tests/cross_language/reference-values.json> <output.json>
"""
import json
import sys

reference = json.load(open(sys.argv[1], encoding="utf-8"))
cases = [{"name": key.removeprefix("outermorphism-"), "in": value["Inputs"], "out": value["Outputs"]}
         for key, value in reference.items() if key.startswith("outermorphism-")]
json.dump(cases, open(sys.argv[2], "w", encoding="utf-8"), separators=(",", ":"))
