"""
convert_gpt2.py -- training checkpoint (.npz, model/save_load_gpu.py format) ->
Hugging Face style release directory. CPU only; never imports gpu_array.

  CUDA_VISIBLE_DEVICES= python3 scripts/hf_release/convert_gpt2.py \
      --checkpoint checkpoints/large_s256_100k/best.npz \
      --tokenizer checkpoints/gpt2_gpu/tokenizer.json \
      --out release/gpt2-large-wiki

Writes into --out (refuses a non-empty directory unless --force; refuses any path
under checkpoints/; the checkpoint is opened read-only):
  model.safetensors    float32, stock GPT-2 names, + `lm_head.bias` (see below)
  config.json          model_type gpt2 (gelu_new, eps 1e-5, n_positions = max_seq_len)
  bpe_tokenizer.json   the project's own BPE file, byte-for-byte (NOT an HF tokenizer)
  gpt2_wiki.py         standalone loader (numpy / torch) + tokenizer
  release_info.json    source step, best_val_loss, param count

Parameter order in the checkpoint (GPT.parameters() in model/gpt_gpu.py):
  0 token_weight (V, D)      1 pos_weight (max_seq_len, D)
  per block, 12 arrays:  ln1 gamma, beta | W_qkv (D, 3D), b_qkv | W_o (D, D), b_o |
                         ln2 gamma, beta | W1 (D, d_ff), b1 | W2 (d_ff, D), b2
  final_norm gamma, beta     lm_head_bias (V,)
Linear layers are y = x @ W + b with W (in, out): the layout of HF `Conv1D`, so no
transpose. W_qkv is packed [Q | K | V] along the output axis, as HF c_attn.

NOT stock: `lm_head.bias`. Stock GPT2LMHeadModel has a bias-free, tied LM head; it
ignores this tensor on load and its logits are then short by exactly the bias.
Optimizer moments (optimizer_m_*, optimizer_v_*) are not exported.
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PER_BLOCK = 12
BLOCK_NAMES = [
    "ln_1.weight", "ln_1.bias",
    "attn.c_attn.weight", "attn.c_attn.bias",
    "attn.c_proj.weight", "attn.c_proj.bias",
    "ln_2.weight", "ln_2.bias",
    "mlp.c_fc.weight", "mlp.c_fc.bias",
    "mlp.c_proj.weight", "mlp.c_proj.bias",
]
LM_BIAS_KEY = "lm_head.bias"


def hf_names(n_layers):
    """Checkpoint index -> state-dict name, in checkpoint order."""
    names = ["transformer.wte.weight", "transformer.wpe.weight"]
    for i in range(n_layers):
        names.extend(f"transformer.h.{i}.{n}" for n in BLOCK_NAMES)
    names.extend(["transformer.ln_f.weight", "transformer.ln_f.bias", LM_BIAS_KEY])
    return names


def expected_shapes(cfg):
    V, D, F, P = cfg["vocab_size"], cfg["d_model"], cfg["d_ff"], cfg["max_seq_len"]
    block = [(D,), (D,), (D, 3 * D), (3 * D,), (D, D), (D,),
             (D,), (D,), (D, F), (F,), (F, D), (D,)]
    return [(V, D), (P, D)] + block * cfg["n_layers"] + [(D,), (D,), (V,)]


def read_checkpoint(path):
    """Returns (config, {hf name: float32 array}, info). Reads param_* only."""
    with np.load(path) as data:
        files = set(data.files)
        if "config" not in files:
            raise ValueError(f"{path} stores no model config; cannot infer the architecture")
        cfg = json.loads(data["config"].tobytes().decode("utf-8"))
        for k in ("vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "max_seq_len"):
            if k not in cfg:
                raise ValueError(f"checkpoint config has no '{k}'")
        if cfg["d_model"] % cfg["n_heads"]:
            raise ValueError("d_model is not a multiple of n_heads")
        names = hf_names(cfg["n_layers"])
        shapes = expected_shapes(cfg)
        n_ckpt = sum(1 for k in files if k.startswith("param_"))
        if n_ckpt != len(names):
            raise ValueError(f"checkpoint has {n_ckpt} parameter arrays, the config implies "
                             f"{len(names)}")
        tensors = {}
        for i, (name, shape) in enumerate(zip(names, shapes)):
            a = data[f"param_{i}"]
            if tuple(a.shape) != shape:
                raise ValueError(f"param_{i} ({name}) has shape {tuple(a.shape)}, expected {shape}")
            if not np.isfinite(a).all():
                raise ValueError(f"param_{i} ({name}) holds non-finite values")
            tensors[name] = np.ascontiguousarray(a, dtype=np.float32)
        info = {"n_parameters": int(sum(t.size for t in tensors.values()))}
        if "step" in files:
            info["step"] = int(np.asarray(data["step"]).reshape(-1)[0])
        if "best_val_loss" in files:
            info["best_val_loss"] = float(np.asarray(data["best_val_loss"]).reshape(-1)[0])
    return cfg, tensors, info


def hf_config(cfg, bos_id=2, eos_id=3, pad_id=0):
    return {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": cfg["vocab_size"],
        "n_positions": cfg["max_seq_len"],
        "n_ctx": cfg["max_seq_len"],
        "n_embd": cfg["d_model"],
        "n_layer": cfg["n_layers"],
        "n_head": cfg["n_heads"],
        "n_inner": cfg["d_ff"],
        "activation_function": "gelu_new",
        "layer_norm_epsilon": 1e-5,
        "initializer_range": 0.02,
        "resid_pdrop": cfg.get("dropout", 0.1),
        "embd_pdrop": cfg.get("dropout", 0.1),
        "attn_pdrop": 0.0,
        "tie_word_embeddings": True,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "torch_dtype": "float32",
        "lm_head_bias": True,
    }


def _under(path, parent):
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return path == parent or path.startswith(parent + os.sep)


def convert(checkpoint, out_dir, tokenizer=None, force=False):
    from safetensors.numpy import save_file

    repo = os.path.dirname(os.path.dirname(HERE))
    if _under(out_dir, os.path.join(repo, "checkpoints")) or \
            _under(out_dir, os.path.dirname(os.path.realpath(checkpoint))):
        raise SystemExit(f"refusing to write a release into a checkpoint directory: {out_dir}")
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        raise SystemExit(f"{out_dir} is not empty; pass --force to replace the release files")
    os.makedirs(out_dir, exist_ok=True)

    cfg, tensors, info = read_checkpoint(checkpoint)
    info["source_checkpoint"] = os.path.basename(checkpoint)
    info["format_note"] = ("stock GPT-2 names; lm_head.bias is extra (not in stock "
                           "GPT2LMHeadModel); tokenizer is bpe_tokenizer.json, not an HF tokenizer")

    final = os.path.join(out_dir, "model.safetensors")
    tmp = os.path.join(out_dir, f".tmp-{os.getpid()}-model.safetensors")
    try:
        save_file(tensors, tmp, metadata={"format": "pt"})
        os.chmod(tmp, 0o644)
        os.replace(tmp, final)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    special = {"<BOS>": 2, "<EOS>": 3, "<PAD>": 0}
    if tokenizer:
        with open(tokenizer, "r", encoding="utf-8") as f:
            tok = json.load(f)
        if len(tok["vocab"]) != cfg["vocab_size"]:
            raise SystemExit(f"tokenizer has {len(tok['vocab'])} tokens, model vocab_size is "
                             f"{cfg['vocab_size']}")
        rev = {v: int(k) for k, v in tok["vocab"].items()}
        special = {k: rev[k] for k in special}
        shutil.copyfile(tokenizer, os.path.join(out_dir, "bpe_tokenizer.json"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config(cfg, special["<BOS>"], special["<EOS>"], special["<PAD>"]), f, indent=2)
        f.write("\n")
    with open(os.path.join(out_dir, "release_info.json"), "w") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    shutil.copyfile(os.path.join(HERE, "gpt2_wiki.py"), os.path.join(out_dir, "gpt2_wiki.py"))
    return cfg, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="training checkpoint (.npz) to convert")
    ap.add_argument("--tokenizer", default="checkpoints/gpt2_gpu/tokenizer.json")
    ap.add_argument("--out", default="release/gpt2-large-wiki")
    ap.add_argument("--force", action="store_true", help="write into a non-empty --out")
    args = ap.parse_args()
    cfg, info = convert(args.checkpoint, args.out, args.tokenizer, args.force)
    print(f"wrote {args.out}: {info['n_parameters']:,} parameters, "
          f"L={cfg['n_layers']} D={cfg['d_model']} H={cfg['n_heads']} V={cfg['vocab_size']} "
          f"ctx={cfg['max_seq_len']}, step {info.get('step')}, "
          f"best_val_loss {info.get('best_val_loss')}")


if __name__ == "__main__":
    sys.exit(main())
