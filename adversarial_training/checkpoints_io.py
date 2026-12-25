"""Load weights or stop. The first evaluators loaded with strict=False and, if
the attacker's checkpoint was missing, went on with plain pretrained BART. An
attacker that never learned the attack looks exactly like a perfect defence."""
import os

TIED = ("lm_head.weight", "embed_tokens.weight", "final_logits_bias")     # rebuilt from the shared embedding


def load_weights(model, path, torch):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Refusing to evaluate with untrained weights.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in ckpt.get("model_state_dict", ckpt).items()}
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith(TIED)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"{path} does not fit the model: missing {missing[:3]}, unexpected {result.unexpected_keys[:3]}")
    return ckpt
