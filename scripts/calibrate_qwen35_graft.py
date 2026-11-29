"""Pure-text Qwen3_5ForCausalLM loader (stripping vision/MTP shards) and RMSNorm/QK-norm calibration."""
import copy
import glob
import os
from pathlib import Path
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen3.5-4B"
CALIB_PT = os.environ.get("QWEN35_CALIB_PT", str(REPO_ROOT / "data" / "qwen35_graft_calib.pt"))
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _build_neutral_corpus_ids(tok, n_docs: int = 32, max_len: int = 256):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [r["text"] for r in ds if len(r["text"].strip()) >= 120][:n_docs]
    return [tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids for t in texts]


@torch.no_grad()
def load_qwen35_text_model(model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16) -> Qwen3_5ForCausalLM:
    """Load official Qwen/Qwen3.5-4B safetensors directly into pure-text Qwen3_5ForCausalLM."""
    snap_dir = snapshot_download(model_id, local_files_only=_LOCAL_ONLY)
    cfg = AutoConfig.from_pretrained(snap_dir, local_files_only=True)
    tc = copy.deepcopy(cfg.text_config)
    tc.tie_word_embeddings = True
    tc._attn_implementation = "sdpa"

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3_5ForCausalLM(tc)
    finally:
        torch.set_default_dtype(prev_dt)

    sd = {}
    prefix = "model.language_model."
    for sf in sorted(glob.glob(os.path.join(snap_dir, "*.safetensors"))):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    new_k = "model." + k[len(prefix) :]
                    sd[new_k] = f.get_tensor(k).to(dtype)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    non_lm = [k for k in missing if k != "lm_head.weight"]
    assert not non_lm and not unexpected, f"State dict mismatch: missing={non_lm}, unexpected={unexpected}"
    model.tie_weights()
    model.eval()
    return model


@torch.no_grad()
def calibrate_qwen35(dev: str = None) -> dict:
    if dev is None:
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=_LOCAL_ONLY)
    model = load_qwen35_text_model(MODEL_ID, dtype=torch.bfloat16).to(dev)
    docs = _build_neutral_corpus_ids(tok, n_docs=32)

    n_layers = model.config.num_hidden_layers
    in_rms = [[] for _ in range(n_layers)]
    post_rms = [[] for _ in range(n_layers)]
    final_rms = []
    hooks = []

    for li, layer in enumerate(model.model.layers):
        hooks.append(
            layer.input_layernorm.register_forward_pre_hook(
                lambda mod, inp, idx=li: in_rms[idx].append(inp[0].float().pow(2).mean(dim=-1).sqrt().cpu().reshape(-1))
            )
        )
        hooks.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                lambda mod, inp, idx=li: post_rms[idx].append(inp[0].float().pow(2).mean(dim=-1).sqrt().cpu().reshape(-1))
            )
        )
    hooks.append(
        model.model.norm.register_forward_pre_hook(
            lambda mod, inp: final_rms.append(inp[0].float().pow(2).mean(dim=-1).sqrt().cpu().reshape(-1))
        )
    )

    for ids in docs:
        model(input_ids=ids.to(dev))

    for h in hooks:
        h.remove()

    qk_norms = {}
    for li, layer in enumerate(model.model.layers):
        if layer.block_type == "full_attention":
            qk_norms[li] = {
                "q_gain": (1.0 + layer.self_attn.q_norm.weight.detach().cpu().float()),
                "k_gain": (1.0 + layer.self_attn.k_norm.weight.detach().cpu().float()),
            }

    calib = {
        "model_id": MODEL_ID,
        "d_orig": model.config.hidden_size,
        "num_layers": n_layers,
        "layer_types": list(model.config.layer_types),
        "in_rms_med": [float(torch.cat(x).median().item()) for x in in_rms],
        "post_rms_med": [float(torch.cat(x).median().item()) for x in post_rms],
        "final_rms_med": float(torch.cat(final_rms).median().item()),
        "qk_norms": qk_norms,
    }
    torch.save(calib, CALIB_PT)
    print(f"Saved Qwen 3.5 calibration to {CALIB_PT}: final_rms_med={calib['final_rms_med']:.4f}")
    return calib


if __name__ == "__main__":
    calibrate_qwen35()
