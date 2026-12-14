#!/usr/bin/env python
"""Generic converter: mid-training RL checkpoint (wrapper state_dict) ->
evaluate.py-compatible directory.

Usage:
  python scripts/convert_rl_checkpoint.py --run_dir <dir> --step 1294 --sft_dir <sft final_checkpoint>

Writes <run_dir>/<tag>_eval/ (tag defaults to ckpt<step>), never modifies the source.
"""
import argparse
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sft_dir", required=True,
                    help="source of config/latent_config/generation_config")
    a = ap.parse_args()
    sft_dir = a.sft_dir
    if not os.path.isdir(sft_dir):
        raise SystemExit("missing --sft_dir: %s" % sft_dir)

    src = os.path.join(a.run_dir, "checkpoint-%d" % a.step)
    tag = a.tag or ("ckpt%d" % a.step)
    out = os.path.join(a.run_dir, tag + "_eval")
    if not os.path.isdir(src):
        raise SystemExit("missing checkpoint: " + src)
    os.makedirs(out, exist_ok=True)

    base, policy = {}, {}
    with safe_open(os.path.join(src, "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("policy_head."):
                policy[k[len("policy_head."):]] = f.get_tensor(k)
            elif k == "model.lm_head.weight":
                continue  # tied to embed_tokens (verified maxdiff=0)
            elif k.startswith("model."):
                base[k[len("model."):]] = f.get_tensor(k)
            else:
                base[k] = f.get_tensor(k)

    save_file(base, os.path.join(out, "model.safetensors"))
    torch.save({"policy_head": policy, "alignment_projector": None},
               os.path.join(out, "laser_wrapper.pt"))
    print("[convert] %s -> %s | base=%d policy=%d" % (src, out, len(base), len(policy)))

    for name in ["config.json", "latent_config.json", "generation_config.json"]:
        p = os.path.join(sft_dir, name)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, name))
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "added_tokens.json", "special_tokens_map.json", "chat_template.jinja"]:
        for src_dir in (src, sft_dir):
            p = os.path.join(src_dir, name)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, name))
                break
    for name in ["config.json", "latent_config.json", "tokenizer.json"]:
        if not os.path.exists(os.path.join(out, name)):
            raise SystemExit("converted output is missing %s" % name)


if __name__ == "__main__":
    main()
