"""Write tests/data_new_modules.json: reference data for nuga.linalg, nuga.algebra, nuga.symmetry and nuga.signals.

The cases are those of the equivalence fixtures of NuGA-Rust, which its script tools/gen_fixtures.py records from
NuGApy, and of the cross-language reference values that NuGA.NET writes for the tests of NuGApy.

Usage:  python gen_new_modules.py <nuga-rs/fixtures> <NuGApy/tests/cross_language/reference-values.json> <output.json>
"""
import json
import sys
from pathlib import Path

fixtures, reference, output = map(Path, sys.argv[1:4])
result = {"net": json.loads(reference.read_text(encoding="utf-8"))}
for name in ("equivalence.json", "signals.json"):
    for case in json.loads((fixtures / name).read_text(encoding="utf-8"))["cases"]:
        op = case["op"]
        if name == "signals.json" or op.split(".")[0] in ("algebra", "linalg", "specs", "symmetry"):
            result.setdefault(op.replace(".", "_"), []).append({"id": case["id"], "in": case["in"], "out": case["out"]})
output.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
print({k: len(v) for k, v in result.items()}, output.stat().st_size, "bytes")
