#!/usr/bin/env python3
"""
Build an SD1.5 pipeline that speaks the FLUX.1 16-channel latent space.

Follows the plan in README.md:

  Step 1  Widen the SD1.5 UNet latent I/O from 4 -> 16 channels
            conv_in.weight   (320, 4, 3, 3) -> (320, 16, 3, 3)   new *input* ch
            conv_out.weight  (4, 320, 3, 3) -> (16, 320, 3, 3)   new *output* ch
            conv_out.bias    (4,)           -> (16,)
          conv_in's bias is indexed by *output* channels, so it carries over
          untouched -- only conv_out's bias grows.

  Step 2  Initialize the new channels
            default     zeros: the new channels are inert, so the pretrained
                        4-channel behaviour is preserved exactly
            --randnew   mean of the existing channels + Gaussian noise scaled
                        to the tensor's own std (same scheme as
                        ai-training/trainer/vae/expand_vae.py)

  Step 3  Swap the SD1.5 f8c4 VAE for the FLUX.1 f8c16 VAE

  Step 4  Swap SD1.5's 77-token CLIP for LongCLIP's 248-token text encoder

  Step 5  Save a normal diffusers pipeline directory; test with test_merge.py

Test load:
  pipe = StableDiffusionPipeline.from_pretrained(OUTDIR, torch_dtype=torch.float16).to("cuda")
"""

import jsonargparse as argparse
from pathlib import Path

import torch
import torch.nn as nn
from diffusers import AutoencoderKL, StableDiffusionPipeline
from transformers import CLIPTextModel, CLIPTokenizer


NEW_C = 16
FLUX_VAE = "black-forest-labs/FLUX.1-schnell"
LONG_CLIP = "zer0int/LongCLIP-GmP-ViT-L-14"
REPO_ID = "opendiffusionai/sd-flux1"
VAE_REPO_ID = "opendiffusionai/vae-flux1schnell-sd"


def _new_conv_like(conv: nn.Conv2d, *, in_c: int, out_c: int) -> nn.Conv2d:
    if conv.groups != 1:
        raise ValueError(f"Unsupported: conv.groups={conv.groups} (expected 1)")
    new_conv = nn.Conv2d(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    return new_conv


def _expand_channels(
    src: torch.Tensor,
    dim: int,
    add_c: int,
    *,
    randnew: bool,
    std_scale: float,
) -> torch.Tensor:
    """
    Append add_c channels to `src` along `dim`.

    randnew=False: new channels are all zero, i.e. they "do nothing".
    randnew=True:  new channels start at the mean of all existing channels
                   along that dim, plus Gaussian noise at std_scale of src's
                   overall std -- the expand_vae.py initialization.
    """
    if add_c == 0:
        return src.clone()

    if randnew:
        base = src.mean(dim=dim, keepdim=True)
        repeats = [1] * src.dim()
        repeats[dim] = add_c
        extra = base.repeat(repeats)

        weight_std = float(src.detach().std().item())
        noise_std = weight_std * std_scale if weight_std > 0 else std_scale
        extra = extra + torch.randn_like(extra) * noise_std
    else:
        shape = list(src.shape)
        shape[dim] = add_c
        extra = torch.zeros(shape, dtype=src.dtype, device=src.device)

    return torch.cat([src, extra], dim=dim)


def _expand_unet_latent_io(unet, new_c: int, *, randnew: bool, std_scale: float) -> None:
    old_in = int(unet.config.in_channels)
    old_out = int(unet.config.out_channels)

    if old_in != 4 or old_out != 4:
        raise ValueError(f"Expected SD1.5 UNet 4->4, got in={old_in}, out={old_out}")

    add_in = new_c - old_in
    add_out = new_c - old_out

    # conv_in: (320, 4, 3, 3) -> (320, 16, 3, 3); grow the *input* channel dim
    old = unet.conv_in
    new = _new_conv_like(old, in_c=new_c, out_c=old.out_channels)
    with torch.no_grad():
        new.weight.copy_(
            _expand_channels(old.weight.data, 1, add_in, randnew=randnew, std_scale=std_scale)
        )
        if old.bias is not None:
            # per-output-channel, unaffected by widening the input
            new.bias.copy_(old.bias.data)
    unet.conv_in = new

    # conv_out: (4, 320, 3, 3) -> (16, 320, 3, 3); grow the *output* channel dim
    old = unet.conv_out
    new = _new_conv_like(old, in_c=old.in_channels, out_c=new_c)
    with torch.no_grad():
        new.weight.copy_(
            _expand_channels(old.weight.data, 0, add_out, randnew=randnew, std_scale=std_scale)
        )
        if old.bias is not None:
            new.bias.copy_(
                _expand_channels(old.bias.data, 0, add_out, randnew=randnew, std_scale=std_scale)
            )
    unet.conv_out = new

    unet.register_to_config(in_channels=new_c, out_channels=new_c)
    print(f"UNet latent I/O: in {old_in}->{new_c}, out {old_out}->{new_c}")


def _stamp_provenance(
    pipe,
    new_c: int,
    *,
    repo_id: str,
    source: str,
    vae_repo_id: str,
    vae_source: str,
    randnew: bool,
    std_scale: float,
) -> None:
    """
    Record what this model is in the saved UNet/VAE configs and model_index.json.

    This also overwrites the inherited _name_or_path on both, which otherwise
    still points at the local HF cache directory the weights were read from --
    not something to ship in a published model.

    The VAE gets its own repo id rather than the pipeline's: _fold_shift_factor
    enables quant_conv/post_quant_conv and nulls shift_factor, so the VAE saved
    here is a derivative that no longer matches its upstream repo, and it is
    published separately for reuse outside this pipeline.
    """
    init = (
        f"mean of the existing channels + Gaussian noise at {std_scale} of tensor std"
        if randnew
        else "zeros, i.e. inert"
    )
    pipe.unet.register_to_config(
        _name_or_path=repo_id,
        _derived_from=source,
        _latent_expansion_note=[
            f"SD1.5 UNet widened from 4 to {new_c} latent channels by create_sd_flux.py,",
            f"to match the {new_c}-channel FLUX.1 VAE in this pipeline's vae/ directory.",
            "  conv_in.weight  grew along the input-channel dim",
            "  conv_out.weight and conv_out.bias grew along the output-channel dim",
            "  conv_in.bias    is indexed by output channels, so it is unchanged",
            f"In every case channels 0..3 are the original SD1.5 weights and 4..{new_c - 1}",
            f"are new. The new channels were initialized to: {init}.",
        ],
    )
    pipe.vae.register_to_config(_name_or_path=vae_repo_id, _derived_from=vae_source)
    pipe.register_to_config(_name_or_path=repo_id)
    print(f"Provenance: _name_or_path={repo_id}, _derived_from={source}")
    print(f"Provenance: vae _name_or_path={vae_repo_id}, _derived_from={vae_source}")


def _load_vae(ref: str) -> AutoencoderKL:
    """Accept either a diffusers pipeline (with a vae/ subdir) or a VAE-only dir/repo."""
    p = Path(ref)
    if (p / "config.json").is_file():
        return AutoencoderKL.from_pretrained(ref, torch_dtype=torch.float32)
    return AutoencoderKL.from_pretrained(ref, subfolder="vae", torch_dtype=torch.float32)


def _fold_shift_factor(vae: AutoencoderKL, source: str) -> AutoencoderKL:
    """
    Bake shift_factor into the VAE weights so a plain SD pipeline decodes right.

    StableDiffusionPipeline only knows about scaling_factor:
        encode:  z = vae.encode(x).sample() * scaling_factor
        decode:  vae.decode(z / scaling_factor)

    The FLUX VAE additionally needs a shift:
        encode:  z = (sample - shift_factor) * scaling_factor
        decode:  vae.decode(z / scaling_factor + shift_factor)

    FLUX leaves quant_conv/post_quant_conv disabled, so we can enable them as
    identity 1x1 convs carrying the shift in their bias:
        quant_conv      identity, bias -shift on the mean half, 0 on logvars
        post_quant_conv identity, bias +shift
    That is exactly equivalent, and shift_factor is then cleared from the config
    so nothing applies it a second time.
    """
    cfg = dict(vae.config)
    shift = cfg.get("shift_factor")
    if not shift:
        print("VAE shift_factor: none, nothing to fold")
        return vae

    shift = float(shift)
    c = int(cfg["latent_channels"])

    if cfg.get("use_quant_conv") or cfg.get("use_post_quant_conv"):
        raise ValueError(
            "VAE already has quant_conv/post_quant_conv; refusing to overwrite them. "
            "Re-run with --no-shift-fold and handle shift_factor downstream."
        )

    cfg["use_quant_conv"] = True
    cfg["use_post_quant_conv"] = True
    cfg["shift_factor"] = None

    # from_config builds in torch's default dtype (float32), which is what the rest
    # of this script uses -- an explicit .to(torch.float32) here would be a no-op that
    # only triggers diffusers' "modules that should be kept in float32" warning.
    new_vae = AutoencoderKL.from_config(cfg)
    missing, unexpected = new_vae.load_state_dict(vae.state_dict(), strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys re-loading VAE: {unexpected}")
    expected_missing = {
        "quant_conv.weight", "quant_conv.bias",
        "post_quant_conv.weight", "post_quant_conv.bias",
    }
    if set(missing) != expected_missing:
        raise ValueError(f"Unexpected missing keys re-loading VAE: {sorted(missing)}")

    with torch.no_grad():
        new_vae.quant_conv.weight.copy_(torch.eye(2 * c).view(2 * c, 2 * c, 1, 1))
        new_vae.quant_conv.bias.zero_()
        new_vae.quant_conv.bias[:c] = -shift          # means only; logvars untouched

        new_vae.post_quant_conv.weight.copy_(torch.eye(c).view(c, c, 1, 1))
        new_vae.post_quant_conv.bias.fill_(shift)

    # Leave a trail in the saved config.json. JSON has no comment syntax, so these
    # go in as underscore-prefixed keys: diffusers writes them out verbatim and
    # ignores them on load, whereas a plain key would warn on every load.
    new_vae.register_to_config(
        _shift_factor_folded=shift,
        _shift_factor_source=source,
        _shift_factor_note=[
            f"This is the {source} VAE, adapted for StableDiffusionPipeline by create_sd_flux.py.",
            "That pipeline applies vae.config.scaling_factor but has no notion of shift_factor,",
            f"so the required shift of {shift} is baked into the weights instead of the config:",
            f"  quant_conv      = identity 1x1 conv, bias -{shift} on mean channels 0..{c - 1},",
            f"                    bias 0 on logvar channels {c}..{2 * c - 1}",
            f"  post_quant_conv = identity 1x1 conv, bias +{shift} on all {c} channels",
            "The original VAE leaves both convs disabled; they are enabled here purely to carry",
            "the shift. shift_factor is therefore null on purpose -- encode and decode already",
            "account for it internally. Do not re-apply it.",
        ],
    )

    print(f"VAE shift_factor: {shift} folded into identity quant_conv/post_quant_conv")
    return new_vae


def _swap_vae(pipe, vae_ref: str, new_c: int, *, fold_shift: bool) -> None:
    vae = _load_vae(vae_ref)

    got_c = int(vae.config.latent_channels)
    if got_c != new_c:
        raise ValueError(f"VAE at {vae_ref} has {got_c} latent channels, expected {new_c}")

    old_scale = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    new_scale = 2 ** (len(vae.config.block_out_channels) - 1)
    if old_scale != new_scale:
        raise ValueError(f"VAE downscale mismatch: SD is f{old_scale}, new VAE is f{new_scale}")

    if fold_shift:
        vae = _fold_shift_factor(vae, vae_ref)
    elif vae.config.shift_factor:
        print(
            f"WARNING: VAE shift_factor={vae.config.shift_factor} left in place, but "
            "StableDiffusionPipeline ignores it -- latents will be offset on decode"
        )

    pipe.register_modules(vae=vae)
    print(
        f"VAE: swapped in {vae_ref} "
        f"(f{new_scale}c{got_c}, scaling_factor={vae.config.scaling_factor})"
    )


def _swap_text_encoder(pipe, clip_ref: str) -> None:
    """
    Swap SD1.5's 77-token CLIP for LongCLIP's 248-token one.

    Both are ViT-L/14 text towers with hidden_size 768, so the UNet's cross-attention
    layers accept the new embeddings unchanged -- only the sequence length grows.

    The tokenizer is the half that actually has to be kept in step. StableDiffusionPipeline
    pads and truncates prompts to tokenizer.model_max_length, so a tokenizer still reporting
    77 would silently cut every prompt at 77 tokens and the longer encoder would buy nothing.
    We therefore drive model_max_length off the encoder's own position-embedding count rather
    than trusting whatever the tokenizer config happens to ship with.
    """
    print("Loading LONG CLIP")
    text_encoder = CLIPTextModel.from_pretrained(clip_ref, torch_dtype=torch.float32)
    tokenizer = CLIPTokenizer.from_pretrained(clip_ref)

    want_dim = int(pipe.unet.config.cross_attention_dim)
    got_dim = int(text_encoder.config.hidden_size)
    if got_dim != want_dim:
        raise ValueError(
            f"Text encoder at {clip_ref} has hidden_size {got_dim}, but this UNet's "
            f"cross-attention expects {want_dim}"
        )

    old_ctx = int(pipe.tokenizer.model_max_length)
    new_ctx = int(text_encoder.config.max_position_embeddings)
    if int(tokenizer.model_max_length) != new_ctx:
        print(f"Tokenizer model_max_length: {tokenizer.model_max_length} -> {new_ctx}")
        tokenizer.model_max_length = new_ctx

    pipe.register_modules(text_encoder=text_encoder, tokenizer=tokenizer)
    print(
        f"Text encoder: swapped in {clip_ref} "
        f"(context {old_ctx}->{new_ctx} tokens, hidden_size {got_dim})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Widen the SD1.5 UNet to 16 latent channels and fit it with the FLUX.1 VAE."
    )
    ap.add_argument("--model", default="runwayml/stable-diffusion-v1-5", help="Repo id or local path")
    ap.add_argument("--out", default="merged-model", help="Output directory for modified pipeline")
    ap.add_argument("--vae", default=FLUX_VAE, help="16-channel VAE to swap in (repo id or path)")
    ap.add_argument(
        "--text-encoder",
        default=LONG_CLIP,
        help="Long-context CLIP text encoder to swap in (repo id or path)",
    )
    ap.add_argument("--repo-id", default=REPO_ID, help="Repo id to stamp into the saved configs")
    ap.add_argument(
        "--vae-repo-id",
        default=VAE_REPO_ID,
        help="Repo id to stamp into the saved VAE config (it is a derivative of --vae, "
             "so it does not carry the upstream id)",
    )
    ap.add_argument(
        "--randnew",
        action="store_true",
        help="Initialize new UNet channels to the mean of existing channels + noise "
             "(default: zero them out)",
    )
    ap.add_argument(
        "--noise-std-scale",
        type=float,
        default=0.1,
        help="With --randnew: noise std as a fraction of each tensor's own std (1.0 = 100%%)",
    )
    ap.add_argument(
        "--no-shift-fold",
        action="store_true",
        help="Do not bake the VAE's shift_factor into its weights",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.randnew:
        print(f"New channels: mean-of-existing + noise at {args.noise_std_scale} of tensor std")
    else:
        print("New channels: zeroed out (inert -- pass --randnew for mean+noise init)")

    # No safety checker in the output model. It is a CLIP-based NSFW classifier that
    # false-positives hard on noise -- and a 4->16 channel model returns noise until it
    # has been trained -- so it would blank out exactly the images we need to look at.
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )

    _expand_unet_latent_io(
        pipe.unet, NEW_C, randnew=args.randnew, std_scale=args.noise_std_scale
    )
    _swap_vae(pipe, args.vae, NEW_C, fold_shift=not args.no_shift_fold)
    _swap_text_encoder(pipe, args.text_encoder)
    _stamp_provenance(
        pipe, NEW_C,
        repo_id=args.repo_id,
        source=args.model,
        vae_repo_id=args.vae_repo_id,
        vae_source=args.vae,
        randnew=args.randnew,
        std_scale=args.noise_std_scale,
    )

    pipe.save_pretrained(str(out_dir), safe_serialization=True)
    print(f"Saved modified pipeline to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
