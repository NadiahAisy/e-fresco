"""kunci_config_val.py - SPEC 9.34: tulis fresco_config_val.json dari tune_dev_val.json (9.33),
bukan diketik tangan. Struktur sama dengan kunci_config.py; fresco_config.json tidak diubah."""
import hashlib
import json
import os

import baselines as bl

SRC, OUT = "tune_dev_val.json", "fresco_config_val.json"
SHA16 = "9c19e4b0c016cf3e"          # dicetak tune_dev_val.py saat run 9.33

if os.path.exists(OUT):
    raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
raw = open(SRC, "rb").read().replace(b"\r\n", b"\n")
h = hashlib.sha256(raw).hexdigest()
if h[:16] != SHA16:
    raise SystemExit(f"BERHENTI: sha256 {SRC} {h[:16]} != {SHA16}")
d = json.loads(raw)
eb, ab = bl.load_fresco_params()
c = d["chosen"]
cfg = {"V": float(c["V"]), "gamma": float(c["gamma"]), "n_min": int(c["n_min"]),
       "variant": "V1", "e_bar": float(eb), "a_bar": float(ab),
       "rho": d["rho"], "delta": d["delta"],
       "rule_9_14_gamma0": float(c["gamma"]) == 0.0,
       "spec": "9.34", "tune_source": SRC,
       "tune_dev_sha256": h, "tune_git_head": d["git_head"], "chosen_index": c["index"]}
text = json.dumps(cfg, ensure_ascii=False, indent=1) + "\n"
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print(text)
print(f"sha256 {OUT}", hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])
