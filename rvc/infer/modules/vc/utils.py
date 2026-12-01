import os


def get_index_path_from_model(sid):
    index_root = os.getenv("index_root") or ""
    if not index_root or not os.path.isdir(index_root):
        return ""
    return next(
        (
            f
            for f in [
                os.path.join(root, name)
                for root, _, files in os.walk(index_root, topdown=False)
                for name in files
                if name.endswith(".index") and "trained" not in name
            ]
            if sid.split(".")[0] in f
        ),
        "",
    )


def _load_contentvec_transformers(config):
    import torch
    import torch.nn as nn
    from transformers import HubertConfig, HubertModel

    class HubertModelWithFinalProj(HubertModel):
        def __init__(self, hf_config):
            super().__init__(hf_config)
            self.final_proj = nn.Linear(
                hf_config.hidden_size, hf_config.classifier_proj_size
            )

        def extract_features(self, source, padding_mask=None, output_layer=12):
            out = self(source, output_hidden_states=True)
            if out.hidden_states and output_layer < len(out.hidden_states):
                hs = out.hidden_states[output_layer]
            else:
                hs = out.last_hidden_state
            return (hs, None)

    model_id = os.environ.get("CONTENTVEC_DIR") or "lengyue233/content-vec-best"
    hf_config = HubertConfig.from_pretrained(model_id)
    hubert_model = HubertModelWithFinalProj(hf_config)

    local_bin = os.path.join(model_id, "pytorch_model.bin")
    if os.path.isdir(model_id) and os.path.exists(local_bin):
        bin_path = local_bin
    else:
        from huggingface_hub import hf_hub_download

        bin_path = hf_hub_download(repo_id=model_id, filename="pytorch_model.bin")

    sd = torch.load(bin_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    model_keys = set(hubert_model.state_dict().keys())
    remapped_sd = {}
    for k, v in sd.items():
        new_k = k
        if k.endswith(".weight_g"):
            cand = k[: -len(".weight_g")] + ".parametrizations.weight.original0"
            if cand in model_keys:
                new_k = cand
        elif k.endswith(".weight_v"):
            cand = k[: -len(".weight_v")] + ".parametrizations.weight.original1"
            if cand in model_keys:
                new_k = cand
        elif k.endswith(".parametrizations.weight.original0"):
            cand = k[: -len(".parametrizations.weight.original0")] + ".weight_g"
            if cand in model_keys:
                new_k = cand
        elif k.endswith(".parametrizations.weight.original1"):
            cand = k[: -len(".parametrizations.weight.original1")] + ".weight_v"
            if cand in model_keys:
                new_k = cand
        remapped_sd[new_k] = v

    missing, unexpected = hubert_model.load_state_dict(remapped_sd, strict=False)
    real_missing = [k for k in missing if k != "masked_spec_embed"]
    print(f"[hubert] loaded content-vec-best: missing={missing} unexpected={unexpected}", flush=True)
    if real_missing:
        raise RuntimeError(f"ContentVec missing critical weights: {real_missing}")

    hubert_model = hubert_model.to(config.device)
    if config.is_half:
        hubert_model = hubert_model.half()
    else:
        hubert_model = hubert_model.float()
    return hubert_model.eval()


def load_hubert(config):
    hubert_pt = os.path.join("assets", "hubert", "hubert_base.pt")
    if os.path.exists(hubert_pt):
        try:
            from fairseq import checkpoint_utils

            models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
                [hubert_pt],
                suffix="",
            )
            hubert_model = models[0]
            hubert_model = hubert_model.to(config.device)
            if config.is_half:
                hubert_model = hubert_model.half()
            else:
                hubert_model = hubert_model.float()
            return hubert_model.eval()
        except ImportError:
            pass

    return _load_contentvec_transformers(config)
