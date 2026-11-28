#!/usr/bin/env python3
"""ESM3 layer check, run inside the image from the repo root: layer 48 of a MultiPLM store must match an esm-graph {meta, id: (L, d)} L48 .pt for the same proteins, and every other stored layer must be finite, row-aligned and distinct from layer 48 (python - <s>.index.json <tag>_L48.pt < tests/check_esm3_layers.py; needs embed.pooling [tokens] and embed.sequence true)."""
###################################### DEPENDENCIES_AND_CONSTANTS
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path.cwd() / "src"))
import store
N_LAYERS = 48
MAX_PROTEINS = 200
MIN_MEDIAN_COS, MIN_COS = 0.999, 0.99
MAX_DISTINCT_COS = 0.999
###################################### HELPER_FUNCTIONS
def cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-residue cosine of two residues x dim matrices."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
def check(name: str, ok: bool, detail: str) -> bool:
    """Print and return one check."""
    print(f"[PYTHON-INFO] {'ok' if ok else '!! FAILED'} {name}: {detail}", flush=True)
    return ok
###################################### MAIN
def main() -> None:
    """Header, layer 48 against the esm-graph export, then each intermediate layer against layer 48."""
    idx, pt = Path(sys.argv[1]), Path(sys.argv[2])
    index, ids = json.loads(idx.read_text()), json.loads(idx.with_name(idx.name.replace(".index.json", ".ids.json")).read_text())
    meta, ref = index["metadata"], torch.load(pt, map_location="cpu", weights_only=False)
    layers, rmeta = json.loads(meta["layers"]), ref.pop("meta")
    ok = [check("header", N_LAYERS in layers and store.key(N_LAYERS, "tokens") in index["keys"] and store.SEQUENCE in index["keys"] and "before the final norm" in meta.get("last_layer", ""), f"layers {layers}, keys {sorted(index['keys'])}, last_layer: {meta.get('last_layer')}")]
    if not ok[0]: sys.exit(1)
    common = [p for p in ids if p in ref]
    same = [(p, ids[p]) for p, s in zip(common, store.read_sequence(idx, [ids[p] for p in common])) if s == rmeta["sequences"][p]][:MAX_PROTEINS]
    ok.append(check("proteins compared", bool(same), f"{len(same)} with identical sequences ({len(common)} shared ids, {len(ids)} in the store, {len(ref)} in the .pt)"))
    rows = [r for _, r in same]
    last = store.read_rows(idx, rows, store.key(N_LAYERS, "tokens"))
    c = np.concatenate([cosines(a, ref[p].float().numpy()) for (p, _), a in zip(same, last)]) if same else np.zeros(1)
    rel = np.median([np.linalg.norm(a - ref[p].float().numpy()) / np.linalg.norm(ref[p].float().numpy()) for (p, _), a in zip(same, last)]) if same else 1.0
    ok.append(check(f"layer {N_LAYERS} vs esm-graph", float(np.median(c)) >= MIN_MEDIAN_COS and float(c.min()) >= MIN_COS, f"residue cosine median {np.median(c):.5f}, min {c.min():.5f}; median relative L2 difference {rel:.4f}"))
    for k in [k for k in layers if k != N_LAYERS]:
        mid = store.read_rows(idx, rows, store.key(k, "tokens"))
        shapes = all(a.shape == b.shape for a, b in zip(mid, last)) and all(np.isfinite(a).all() for a in mid)
        ck = np.concatenate([cosines(a, b) for a, b in zip(mid, last)]) if mid else np.ones(1)
        ok.append(check(f"layer {k}", shapes and float(np.median(ck)) < MAX_DISTINCT_COS, f"finite and row-aligned {shapes}; cosine to layer {N_LAYERS} median {np.median(ck):.4f}; mean residue norm {np.mean([np.linalg.norm(a, axis=1).mean() for a in mid]):.1f} vs {np.mean([np.linalg.norm(a, axis=1).mean() for a in last]):.1f}"))
    sys.exit(0 if all(ok) else 1)
if __name__ == "__main__":
    main()
