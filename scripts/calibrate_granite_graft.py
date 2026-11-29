"""Calibrate per-layer median RMS (t>=1), MLP neuron importance ranking, and optional PCA basis for Granite 4.2 3B."""
import os
import time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "ibm-granite/granite-4.2-3b"
SUBSPACE_PT = os.environ.get("GRANITE_SUBSPACE_PT", str(REPO_ROOT / "data" / "granite_subspace_calib.pt"))
OUT_PT = os.environ.get("GRANITE_CALIB_PT", str(REPO_ROOT / "data" / "granite_graft_calib.pt"))
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"


@torch.no_grad()
def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=_LOCAL_ONLY)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY).to(dev)
    model.eval()

    sub = torch.load(SUBSPACE_PT, weights_only=True) if os.path.exists(SUBSPACE_PT) else None
    ranked_coords = sub["ranked_coords"] if sub is not None else list(range(model.config.hidden_size))
    n_layers = model.config.num_hidden_layers
    d = model.config.hidden_size

    ds_gsm = load_dataset("openai/gsm8k", "main", split="train[:24]")
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train[:24]")
    texts = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in ds_gsm]
    texts += [f"Question: {r['question']}\nChoices: {', '.join(r['choices']['text'])}\nAnswer: {r['answerKey']}" for r in ds_arc]

    in_rms_samples = [[] for _ in range(n_layers)]
    post_rms_samples = [[] for _ in range(n_layers)]
    final_rms_samples = []
    cov = torch.zeros((d, d), dtype=torch.float64)
    n_vec = 0

    handles = []
    for li, layer in enumerate(model.model.layers):
        def make_in_hk(idx):
            def _hk(_m, inp):
                x = inp[0][0, 1:].float()  # exclude t=0 sink
                if x.shape[0] > 0:
                    in_rms_samples[idx].append(x.pow(2).mean(dim=-1).sqrt().cpu())
            return _hk

        def make_post_hk(idx):
            def _hk(_m, inp):
                x = inp[0][0, 1:].float()
                if x.shape[0] > 0:
                    post_rms_samples[idx].append(x.pow(2).mean(dim=-1).sqrt().cpu())
            return _hk

        handles.append(layer.input_layernorm.register_forward_pre_hook(make_in_hk(li)))
        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(make_post_hk(li)))

    def _final_hk(_m, inp):
        x = inp[0][0, 1:].float()
        if x.shape[0] > 0:
            final_rms_samples.append(x.pow(2).mean(dim=-1).sqrt().cpu())

    handles.append(model.model.norm.register_forward_pre_hook(_final_hk))

    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(dev)
        out = model(ids, output_hidden_states=True, use_cache=False)
        for hs in out.hidden_states:
            x = hs[0, 1:].float().cpu().to(torch.float64)
            if x.shape[0] > 0:
                rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                xn = x / rms
                cov += xn.T @ xn
                n_vec += xn.shape[0]
    cov /= n_vec
    for h in handles:
        h.remove()

    rms_in_med = torch.tensor([float(torch.cat(s).median().item()) for s in in_rms_samples], dtype=torch.float64)
    rms_post_med = torch.tensor([float(torch.cat(s).median().item()) for s in post_rms_samples], dtype=torch.float64)
    rms_final_med = float(torch.cat(final_rms_samples).median().item())

    # Compute Block-1536 and Global-2560 bases on t>=1 covariance
    idx_1536 = torch.tensor(ranked_coords[:1536], dtype=torch.long)
    ev_1536, V_1536 = torch.linalg.eigh(cov[idx_1536][:, idx_1536])
    ev_glob, V_glob = torch.linalg.eigh(cov)

    # Rank MLP neurons per layer by ascending importance ||down_col||_2 * sqrt(||gate_row||_2^2 + ||up_row||_2^2)
    mlp_orders = []
    kv_orders = []
    for li, layer in enumerate(model.model.layers):
        gp = layer.mlp.gate_proj.weight.float()
        up = layer.mlp.up_proj.weight.float()
        dp = layer.mlp.down_proj.weight.float()
        imp = dp.norm(dim=0) * (gp.pow(2).sum(dim=1) + up.pow(2).sum(dim=1)).sqrt()
        mlp_orders.append(torch.argsort(imp).cpu().to(torch.int32))

        ow = layer.self_attn.o_proj.weight.float()
        vw = layer.self_attn.v_proj.weight.float()
        kv_sc = torch.tensor([float((ow[:, h * 320:(h + 1) * 320].norm() * vw[h * 64:(h + 1) * 64, :].norm()).item()) for h in range(8)])
        kv_orders.append(torch.argsort(kv_sc).cpu().to(torch.int32))

    payload = {
        "rms_in_med": rms_in_med,
        "rms_post_med": rms_post_med,
        "rms_final_med": rms_final_med,
        "mlp_orders": torch.stack(mlp_orders, dim=0),
        "kv_orders": torch.stack(kv_orders, dim=0),
        "block1536_idx": idx_1536,
        "block1536_evals": ev_1536,
        "block1536_evecs": V_1536,
        "global_evals_t1": ev_glob,
        "global_evecs_t1": V_glob,
    }
    if sub is not None:
        payload["block1024_idx"] = sub["block1024_idx"]
        payload["block1024_evecs"] = sub["block1024_evecs"]
    os.makedirs(os.path.dirname(OUT_PT), exist_ok=True)
    torch.save(payload, OUT_PT)
    print(f"Saved {OUT_PT} in {time.time()-t0:.1f}s | rms_in[0,19,39]={[round(rms_in_med[i].item(),4) for i in (0,19,39)]} | rms_final={rms_final_med:.4f}")
    print(f"t>=1 K=690 var_frac: block1536={ev_1536[:690].sum()/ev_glob.sum():.5f}, global={ev_glob[:690].sum()/ev_glob.sum():.5f}")


if __name__ == "__main__":
    main()
