"""ESM3 backend (EvolutionaryScale esm, esm-evo venv): the locally downloaded esm3-sm-open-v1 weights only, one protein at a time; residue embeddings of any layer (blocks 1..n-1 through forward hooks on model.transformer.blocks, layer n = output.embeddings, the pre-norm output of block n) and sequence logits (tokenizer columns) with BOS/EOS removed, and structure-track generation written as PDB. Block 1's geometric attention is skipped exactly when no frame exists (sequence-only input), so memory stays linear in length there. No API (Forge/Biohub) access."""
###################################### DEPENDENCIES_AND_CONSTANTS
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import esm.pretrained
import esm.utils.constants.esm3 as esm_constants
from esm.sdk.api import ESMProtein, ESMProteinError, GenerationConfig
from backends import torch_dtype
###################################### HELPER_FUNCTIONS
def skip_frameless(geom: torch.nn.Module) -> None:
    """Give a geometric-attention layer its exact output without the O(L^2 x v_heads x 3) fp32 distance tensor when no residue has a frame (sequence-only input: mask_and_zero_frameless zeroes every position, so the layer returns out_proj(0)); inputs with coordinates take the original path."""
    full = geom.forward
    def forward(s: torch.Tensor, affine: object, affine_mask: torch.Tensor, sequence_id: torch.Tensor | None, chain_id: torch.Tensor) -> torch.Tensor:
        """out_proj(0) when every frame is masked, else the original forward."""
        if affine_mask.any(): return full(s, affine, affine_mask, sequence_id, chain_id)
        return geom.out_proj(s.new_zeros(*s.shape[:-1], geom.out_proj.in_features))
    geom.forward = forward
def load(spec: dict, files: Path, device: torch.device, dtype: str) -> SimpleNamespace:
    """Load ESM3-small-open from data/models/esm3_sm_open_v1/files.

    Args:
        spec (dict): Registry row.
        files (Path): Local snapshot of the pinned Hugging Face revision.
        device (torch.device): Target device.
        dtype (str): auto or bf16 (fp32 weights with bf16 autocast where supported, as esm's own logits()), or fp32.

    Returns:
        SimpleNamespace: The backend handle.
    """
    def root(model: str) -> Path:
        """The local snapshot, whatever model name esm asks for."""
        return Path(files)
    esm.pretrained.data_root, esm_constants.data_root = root, root
    model = esm.pretrained.ESM3_sm_open_v0(device)
    _, name = torch_dtype("fp32" if dtype == "fp16" else dtype, device)
    model = model.eval()
    for blk in model.transformer.blocks:
        if getattr(blk, "use_geom_attn", False) and blk.geom_attn.mask_and_zero_frameless: skip_frameless(blk.geom_attn)
    n = len(model.transformer.blocks)
    v = model.tokenizers.sequence.vocab_size
    def residues(seqs: list[str], layers: list[int], logits: bool = False) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray] | None]:
        """Residue matrices of the requested layers (hooked block outputs, layer n = output.embeddings), and the residue logits when asked, one protein at a time."""
        got, reps, lgs = {}, {k: [] for k in layers}, []
        hooks = [model.transformer.blocks[k - 1].register_forward_hook(lambda _m, _i, o, k=k: got.__setitem__(k, o)) for k in layers if k != n]
        try:
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=name == "bf16"):
                for s in seqs:
                    t = model.encode(ESMProtein(sequence=s))
                    out = model(sequence_tokens=t.sequence.unsqueeze(0))
                    got[n] = out.embeddings
                    for k in layers: reps[k].append(got[k][0, 1:len(s) + 1].float().cpu().numpy())
                    if logits: lgs.append(out.sequence_logits[0, 1:len(s) + 1, :v].float().cpu().numpy())
        finally:
            for h in hooks: h.remove()
        return reps, lgs if logits else None
    def fold(seq: str, path: Path, seed: int, steps: int) -> None:
        """Generate the structure track of one sequence (seeded, fp32) and write it as PDB atomically, per-residue pLDDT (0-1) in the B-factor column (to_pdb_string; to_pdb would write a constant 1.0)."""
        torch.manual_seed(seed)
        with torch.no_grad(): got = model.generate(ESMProtein(sequence=seq), GenerationConfig(track="structure", num_steps=steps))
        if isinstance(got, ESMProteinError): raise RuntimeError(f"esm3 generate: {got.error_msg}")
        tmp = Path(path).with_name(Path(path).name + ".tmp")
        tmp.write_text(got.to_pdb_string()); os.replace(tmp, path)
    return SimpleNamespace(dim=model.encoder.sequence_embed.embedding_dim, n_layers=n, max_length=0, dtype=name, one_at_a_time=True, vocab=model.tokenizers.sequence.convert_ids_to_tokens(range(v)), fold=fold, residues=residues)
