"""Shard job end to end with the fake backend (no torch, no GPU): a killed shard resumes from its last complete chunk and the merged result equals an uninterrupted run."""
import json, os, subprocess, sys
import numpy as np
import pytest
from conftest import ROOT, load
store = load("store")

FASTA = "".join(f">p{i}\n{'MKVLAGHWYRTE'[: 3 + i % 9] * (1 + i % 3)}\n" for i in range(23))

@pytest.fixture
def world(tmp_path):
    tsv = tmp_path / "tools.tsv"
    head = open(f"{ROOT}/configs/tools.tsv").readline()
    tsv.write_text(head + "fake_4\tweights\tfake\tmp\thttps://example.invalid/fake\t" + "a" * 40 + "\tw.bin\t0\t4\t3\tall\ttest only\n")
    m = tmp_path / "models" / "fake_4"; (m / "files").mkdir(parents=True); (m / "files" / "w.bin").write_bytes(b"fake weights")
    import hashlib
    (m / "CHECKSUMS").write_text(f"{hashlib.sha256(b'fake weights').hexdigest()}  files/w.bin\n"); (m / "SOURCE.json").write_text(json.dumps(dict(revision="a" * 40)))
    fa = tmp_path / "in.fasta"; fa.write_text(FASTA)
    return tmp_path, dict(os.environ, MP_TOOLS_TSV=str(tsv))

def shard(world, out, k, K, fail=0, extra=(), **env_extra):
    tmp, env = world
    env = dict(env, MP_FAKE_FAIL_AFTER=str(fail), **env_extra) if fail else dict(env, **env_extra)
    return subprocess.run([sys.executable, f"{ROOT}/src/embed.py", "--backend", "fake_4", "--fasta", str(tmp / "in.fasta"), "--shard", str(k), "--shards", str(K), "--chunk_dir", str(out / f"shard_{k}"), "--done", str(out / f"shard_{k}.done.json"),
                           "--models_dir", str(tmp / "models"), "--batch_tokens", "30", "--flush_proteins", "1", "--layers", "[-1, 1]", "--pooling", "[mean, tokens]", "--yaml-in", str(tmp / "none.yaml")] + list(extra), capture_output=True, text=True, env=env)

def merged(world, out, K):
    tmp, env = world
    r = subprocess.run([sys.executable, f"{ROOT}/src/merge.py", "--sample", "s", "--shards", str(K), "--shard_root", str(out), "--out_dir", str(out / "final"), "--yaml-in", str(tmp / "none.yaml")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return out / "final" / "s.index.json"

def test_killed_shard_resumes_and_matches_uninterrupted_run(world):
    tmp, _ = world
    a, b = tmp / "a", tmp / "b"
    for k in (1, 2): assert shard(world, a, k, 2).returncode == 0
    r = shard(world, b, 1, 2, fail=2)
    assert r.returncode != 0 and "simulated kill" in r.stderr
    assert len(store.chunks(b / "shard_1")) == 2 and not (b / "shard_1.done.json").exists()
    r = shard(world, b, 1, 2)
    assert r.returncode == 0 and "resuming shard 1/2" in r.stdout, r.stdout + r.stderr
    assert shard(world, b, 2, 2).returncode == 0
    ia, ib = merged(world, a, 2), merged(world, b, 2)
    ids_a, ids_b = json.loads((ia.parent / "s.ids.json").read_text()), json.loads((ib.parent / "s.ids.json").read_text())
    assert ids_a == ids_b and sorted(ids_a) == sorted(f"p{i}" for i in range(23))
    for k in ("layer_3/mean", "layer_1/mean", "layer_3/tokens"):
        assert all(np.array_equal(x, y) for x, y in zip(store.read_rows(ia, list(range(23)), k), store.read_rows(ib, list(range(23)), k)))
    row = ids_a["p5"]; seq = FASTA.split("\n")[11]
    assert store.read_rows(ia, [row], "layer_3/tokens")[0].shape == (len(seq), 4)
    assert np.allclose(store.read_rows(ia, [row], "layer_3/mean")[0], store.read_rows(ia, [row], "layer_3/tokens")[0].mean(0))
    prov = json.loads((ia.parent / "s.json").read_text())
    assert prov["n"] == 23 and prov["layers"] == [1, 3] and prov["weights_sha256"] and not store.chunks(a / "shard_1")

def test_changed_settings_discard_old_chunks(world):
    tmp, _ = world
    out = tmp / "c"
    assert shard(world, out, 1, 1, fail=1).returncode != 0 and store.chunks(out / "shard_1")
    r = shard(world, out, 1, 1, extra=["--store_dtype", "float16"])
    assert r.returncode == 0 and "discarded" in r.stdout
    idx = merged(world, out, 1)
    assert json.loads(idx.read_text())["keys"]["layer_3/mean"]["dtype"] == "F16"

def test_tampered_weights_stop_the_job(world):
    tmp, _ = world
    (tmp / "models" / "fake_4" / "files" / "w.bin").write_bytes(b"other bytes")
    r = shard(world, tmp / "d", 1, 1)
    assert r.returncode != 0 and "weights check failed" in r.stdout + r.stderr

def test_non_finite_values_stop_the_shard(world):
    tmp, _ = world
    r = shard(world, tmp / "n", 1, 1, MP_FAKE_NAN="1")
    assert r.returncode != 0 and "non-finite" in r.stderr and not store.chunks(tmp / "n" / "shard_1")

def test_backend_shape_must_match_tools_tsv(world):
    tmp, _ = world
    r = shard(world, tmp / "s", 1, 1, MP_FAKE_DIM="5")
    assert r.returncode != 0 and "fix the pins table" in r.stdout + r.stderr

def test_merge_refuses_shards_with_different_compute_dtype(world):
    tmp, _ = world
    out = tmp / "m"
    for k in (1, 2): assert shard(world, out, k, 2).returncode == 0
    m = json.loads((out / "shard_2.done.json").read_text()); m["compute_dtype"] = "bf16"; (out / "shard_2.done.json").write_text(json.dumps(m))
    r = subprocess.run([sys.executable, f"{ROOT}/src/merge.py", "--sample", "s", "--shards", "2", "--shard_root", str(out), "--out_dir", str(out / "final"), "--yaml-in", str(tmp / "none.yaml")], capture_output=True, text=True, env=world[1])
    assert r.returncode != 0 and "different inputs or settings" in r.stdout + r.stderr

def test_writer_failure_does_not_hang(monkeypatch):
    import queue
    monkeypatch.setattr(sys, "argv", ["embed.py"])
    embed = load("embed")
    q, state = queue.Queue(1), dict(error=None)
    q.put("full")
    state["error"] = RuntimeError("writer died")
    assert embed.put(q, "next", state) is False

def test_bf16_detection_ignores_emulation(monkeypatch):
    import types
    seen = {}
    fake = types.SimpleNamespace(float32="f32", float16="f16", bfloat16="bf16", cuda=types.SimpleNamespace(is_bf16_supported=lambda including_emulation=True: seen.setdefault("emu", including_emulation) and False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    import backends
    assert backends.torch_dtype("auto", types.SimpleNamespace(type="cuda")) == ("f32", "fp32") and seen["emu"] is False

def test_logits_and_sequence_are_stored_on_the_token_offsets(world):
    tmp, _ = world
    out = tmp / "l"
    for k in (1, 2): assert shard(world, out, k, 2, extra=["--logits", "--sequence", "--pooling", "[mean]"]).returncode == 0
    idx = merged(world, out, 2)
    index, ids = json.loads(idx.read_text()), json.loads((idx.parent / "s.ids.json").read_text())
    assert index["keys"]["logits/tokens"]["per"] == "residue" and index["keys"]["sequence/tokens"]["dtype"] == "U8"
    seqs = dict(zip([x[1:] for x in FASTA.split("\n")[0::2]], FASTA.split("\n")[1::2]))
    rows = [ids[p] for p in seqs]
    assert store.read_sequence(idx, rows) == list(seqs.values())
    for (p, s), lg in zip(seqs.items(), store.read_rows(idx, rows, "logits/tokens")):
        assert lg.shape == (len(s), 20) and "".join("ACDEFGHIKLMNPQRSTVWY"[j] for j in lg.argmax(1)) == s
    prov = json.loads((idx.parent / "s.json").read_text())
    assert prov["logits_vocab"] == list("ACDEFGHIKLMNPQRSTVWY") and json.loads(index["metadata"]["logits_vocab"]) == prov["logits_vocab"]
    assert index["metadata"]["last_layer"] == prov["last_layer"] == "layer n (-1) is fake backend; layers 1..n-1 are raw block outputs"

def test_turning_logits_on_discards_old_chunks(world):
    tmp, _ = world
    out = tmp / "t"
    assert shard(world, out, 1, 1).returncode == 0
    r = shard(world, out, 1, 1, extra=["--logits"])
    assert r.returncode == 0 and "discarded" in r.stdout and "logits/tokens" in store.chunk_meta(store.chunks(out / "shard_1")[0])["shapes"]

def test_structures_are_written_once_and_failures_recorded(world):
    tmp, _ = world
    out, pdb = tmp / "f", tmp / "pdb"
    extra = ["--structures", "--structure_dir", str(pdb)]
    for k in (1, 2): assert shard(world, out, k, 2, extra=extra, MP_FAKE_FOLD_FAIL="MKVLAG").returncode == 0
    ok = sorted(p.stem for p in pdb.glob("*.pdb"))
    assert ok and all(not s.startswith("MKVLAG") for p, s in zip(FASTA.split("\n")[0::2], FASTA.split("\n")[1::2]) if p[1:] in ok)
    assert not list(pdb.glob("*.tmp"))
    first = (pdb / f"{ok[0]}.pdb").read_text()
    for k in (1, 2): (out / f"shard_{k}.done.json").unlink(); assert shard(world, out, k, 2, extra=extra).returncode == 0
    assert (pdb / f"{ok[0]}.pdb").read_text() == first and len(list(pdb.glob("*.pdb"))) == 23
    prov = json.loads((merged(world, out, 2).parent / "s.json").read_text())
    assert prov["structures"]["written"] + prov["structures"]["present"] == 23 and not prov["structures"]["failed"]

def test_structures_need_a_folder(world):
    tmp, _ = world
    r = shard(world, tmp / "g", 1, 1, extra=["--structures"])
    assert r.returncode != 0 and "--structure_dir" in r.stderr

def test_out_of_memory_protein_is_skipped_recorded_and_merge_runs(world):
    tmp, _ = world
    out = tmp / "o"
    seqs = dict(zip([x[1:] for x in FASTA.split("\n")[0::2]], FASTA.split("\n")[1::2]))
    lost = sorted(p for p, s in seqs.items() if s.startswith("MKVLAGHWYR"))
    for k in (1, 2):
        r = shard(world, out, k, 2, MP_FAKE_OOM="MKVLAGHWYR")
        assert r.returncode == 0 and "not embedded (CUDA out of memory" in r.stdout, r.stdout + r.stderr
    marks = [json.loads((out / f"shard_{k}.done.json").read_text()) for k in (1, 2)]
    assert sorted(i for m in marks for i in m["failed"]) == lost and all("out of memory" in v for m in marks for v in m["failed"].values())
    idx = merged(world, out, 2)
    ids, prov = json.loads((idx.parent / "s.ids.json").read_text()), json.loads((idx.parent / "s.json").read_text())
    assert sorted(prov["failed"]) == lost and sorted(ids) == sorted(set(seqs) - set(lost)) and prov["n"] == len(ids) == 23 - len(lost)
    keep = sorted(ids, key=ids.get)
    assert [len(m) for m in store.read_rows(idx, [ids[p] for p in keep], "layer_3/tokens")] == [len(seqs[p]) for p in keep]

def test_structures_above_the_length_cap_are_skipped_and_recorded(world):
    tmp, _ = world
    out, pdb = tmp / "cap", tmp / "pdbcap"
    for k in (1, 2): assert shard(world, out, k, 2, extra=["--structures", "--structure_dir", str(pdb), "--structure_max_length", "12"]).returncode == 0
    seqs = dict(zip([x[1:] for x in FASTA.split("\n")[0::2]], FASTA.split("\n")[1::2]))
    prov = json.loads((merged(world, out, 2).parent / "s.json").read_text())["structures"]
    assert prov["max_length"] == 12 and sorted(prov["skipped"]) == sorted(p for p, s in seqs.items() if len(s) > 12)
    assert sorted(p.stem for p in pdb.glob("*.pdb")) == sorted(p for p, s in seqs.items() if len(s) <= 12) and prov["written"] == len(list(pdb.glob("*.pdb")))
