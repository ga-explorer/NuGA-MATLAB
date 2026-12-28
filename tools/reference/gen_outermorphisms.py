"""Write tests/data_outermorphisms.json: the shared values of the outermorphisms, the projective maps and
their fits, the coning correction, the bilinear forms, and the integrals and differential forms.

Usage:  python gen_outermorphisms.py <NuGApy/tests/cross_language/reference-values.json> <output.json>
"""
import json
import sys

reference = json.load(open(sys.argv[1], encoding="utf-8"))
cases = [{"name": key.removeprefix("outermorphism-").replace("-", "_"), "in": value["Inputs"], "out": value["Outputs"]}
         for key, value in reference.items() if key.startswith("outermorphism-") or key in ("filter-coning", "bilinear-form", "integration-and-forms")]
json.dump(cases, open(sys.argv[2], "w", encoding="utf-8"), separators=(",", ":"))
