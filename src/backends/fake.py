"""Fake backend for tests (numpy only, no GPU): deterministic residue vectors and logits, and a one-atom-per-residue PDB as structure; MP_FAKE_FAIL_AFTER=n raises on call n+1, MP_FAKE_NAN=1 returns NaN, MP_FAKE_DIM reports another dimension, MP_FAKE_FOLD_FAIL=<prefix> fails folding of matching sequences, MP_FAKE_OOM=<prefix> raises OutOfMemoryError (as torch's) on a batch holding a matching sequence."""
###################################### DEPENDENCIES_AND_CONSTANTS
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
CALLS = {"n": 0}
VOCAB = list("ACDEFGHIKLMNPQRSTVWY")
class OutOfMemoryError(RuntimeError):
    """Stand-in for torch.OutOfMemoryError (same class name)."""
###################################### HELPER_FUNCTIONS
def load(spec: dict, files: Path, device: object, dtype: str) -> SimpleNamespace:
    """Return a backend whose residue vectors, logits and structures are fixed functions of the sequence."""
    dim, fail, nan = spec["dim"], int(os.environ.get("MP_FAKE_FAIL_AFTER") or 0), os.environ.get("MP_FAKE_NAN") == "1"
    def residues(seqs: list[str], layers: list[int], logits: bool = False) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray] | None]:
        """Residue matrices and logits; raises after MP_FAKE_FAIL_AFTER calls."""
        CALLS["n"] += 1
        if fail and CALLS["n"] > fail: raise RuntimeError("fake backend: simulated kill")
        oom = os.environ.get("MP_FAKE_OOM")
        if oom and any(s.startswith(oom) for s in seqs): raise OutOfMemoryError("fake backend: simulated CUDA out of memory")
        reps = {k: [np.array([[np.nan if nan else (ord(c) * (j + 1) + d * k) % 97 / 97.0 for d in range(dim)] for j, c in enumerate(s)], dtype=np.float32) for s in seqs] for k in layers}
        return reps, [np.array([[float(c == a) - j / 100.0 for a in VOCAB] for j, c in enumerate(s)], dtype=np.float32) for s in seqs] if logits else None
    def fold(seq: str, path: Path, seed: int, steps: int) -> None:
        """Write a CA-only PDB on a line; fails when the sequence starts with MP_FAKE_FOLD_FAIL."""
        bad = os.environ.get("MP_FAKE_FOLD_FAIL")
        if bad and seq.startswith(bad): raise RuntimeError("fake backend: simulated fold failure")
        Path(path).write_text("".join(f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {3.8 * i:8.3f}{0.0:8.3f}{seed % 100:8.3f}  1.00  0.00           C\n" for i in range(len(seq))) + "END\n")
    return SimpleNamespace(dim=int(os.environ.get("MP_FAKE_DIM") or dim), n_layers=spec["n_layers"], max_length=0, dtype="fp32", one_at_a_time=False, vocab=VOCAB, fold=fold, residues=residues)
