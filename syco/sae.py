"""Gemma Scope 2 sparse autoencoders, loaded by hand. Meant for Colab (GPU).

A Gemma Scope SAE is a "JumpReLU" autoencoder. For a residual-stream vector x
(size 2560 for Gemma 3 4B):

    pre      = x @ w_enc + b_enc              # one number per feature (16k of them)
    features = pre * (pre > threshold)        # keep only features above their threshold
    x_hat    = features @ w_dec + b_dec       # reconstruction of x

Usually only ~30-60 of the 16k features are non-zero for a given token: that
sparsity is what makes each feature easier to interpret than a raw neuron.

The weights are plain safetensors files on Hugging Face
(google/gemma-scope-2-4b-it, no login needed), e.g.
    resid_post/layer_17_width_16k_l0_medium/params.safetensors
with tensors w_enc [2560, 16384], b_enc, threshold, w_dec [16384, 2560], b_dec.
Residual SAEs exist at layers 9, 17, 22, 29 (25/50/65/85% depth of 34 layers);
widths 16k, 65k, 262k, 1m; L0 "small", "medium", "big".
"""
from __future__ import annotations

import json

import torch

REPO = "google/gemma-scope-2-4b-it"


class JumpReLUSAE(torch.nn.Module):
    def __init__(self, params: dict[str, torch.Tensor], config: dict):
        super().__init__()
        self.config = config
        for name in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec"):
            self.register_buffer(name, params[name].float())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x.float() @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.w_dec + self.b_dec


def load_sae(layer: int = 17, width: str = "16k", l0: str = "medium",
             site: str = "resid_post", device: str = "cuda") -> JumpReLUSAE:
    """Download (once, cached) and load one Gemma Scope 2 SAE."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    folder = f"{site}/layer_{layer}_width_{width}_l0_{l0}"
    params = load_file(hf_hub_download(REPO, f"{folder}/params.safetensors"))
    with open(hf_hub_download(REPO, f"{folder}/config.json")) as f:
        config = json.load(f)
    sae = JumpReLUSAE(params, config).to(device)
    print(f"loaded {REPO}/{folder}: width {config['width']}, target L0 {config['l0']}, "
          f"hook {config['hf_hook_point_in']}")
    return sae


def decoder_layers(model) -> torch.nn.ModuleList:
    """Find the language model's list of transformer blocks.

    Gemma 3 4B is a vision-language checkpoint, so depending on the
    transformers version the text blocks live at model.model.layers or
    model.model.language_model.layers, and there is also a vision tower with
    its own layers. We pick the ModuleList whose length matches the text
    model's number of layers and that is not part of the vision tower.
    """
    n = model.config.get_text_config().num_hidden_layers
    for name, module in model.named_modules():
        if (isinstance(module, torch.nn.ModuleList) and len(module) == n
                and name.endswith("layers") and "vision" not in name):
            return module
    raise RuntimeError("could not find the decoder layers")


@torch.no_grad()
def residuals(backend, messages: list[dict], layer: int) -> torch.Tensor:
    """Residual stream after block `layer` for every token of one chat.

    The chat is rendered with the generation prompt, so the LAST position is
    exactly where the model is about to write its answer. Returns [tokens, d].
    """
    captured = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["h"] = hidden[0].detach()

    handle = decoder_layers(backend.model)[layer].register_forward_hook(hook)
    try:
        ids = backend._template(messages)          # Ma et al.'s chat templating
        backend.model(input_ids=ids)
    finally:
        handle.remove()
    return captured["h"]


def reconstruction_quality(sae: JumpReLUSAE, h: torch.Tensor) -> dict:
    """How well does the SAE reconstruct these activations?

    Position 0 (the BOS token) is skipped: its activations are huge outliers
    and Gemma Scope was not trained on it.
      fve : fraction of variance explained (1.0 = perfect; >~0.7 is usable)
      l0  : average number of active features per token
    """
    x = h[1:].float()
    f = sae.encode(x)
    x_hat = sae.decode(f)
    resid = ((x - x_hat) ** 2).sum()
    total = ((x - x.mean(0)) ** 2).sum()
    return {"fve": float(1 - resid / total), "l0": float((f > 0).sum(-1).float().mean())}


@torch.no_grad()
def feature_top_tokens(sae: JumpReLUSAE, backend, feature: int, k: int = 8) -> list[str]:
    """'Logit lens' label for a feature: the tokens its decoder direction promotes.

    This is a rough first look at what a feature does, not a proper
    interpretation (max-activating examples are better; see Neuronpedia).
    """
    unembed = backend.model.get_output_embeddings().weight      # [vocab, d]
    logits = unembed.float() @ sae.w_dec[feature].to(unembed.device)
    top = torch.topk(logits, k).indices.tolist()
    return [backend.tokenizer.decode([t]) for t in top]
