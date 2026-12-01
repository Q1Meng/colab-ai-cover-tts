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
    import torch.nn as nn
    from transformers import HubertModel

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
    hubert_model = HubertModelWithFinalProj.from_pretrained(model_id)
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
