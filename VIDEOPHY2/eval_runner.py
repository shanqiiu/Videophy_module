#!/usr/bin/env python
"""
VideoPhy-2 AutoEval — One-Click Video Evaluation Runner
=========================================================
Evaluates generated videos on three dimensions:
  - Semantic Adherence (SA):  1-5 scale, does the video match the caption?
  - Physical Commonsense (PC): 1-5 scale, does the video follow physical laws?
  - Physical Rule:            0=violation | 1=adherence | 2=indeterminate

Usage:
  # Single task
  python eval_runner.py --input input.csv --task sa --checkpoint ./videophy_2_auto --output sa.csv
  python eval_runner.py --input input.csv --task pc --checkpoint ./videophy_2_auto --output pc.csv
  python eval_runner.py --input rules.csv --task rule --checkpoint ./videophy_2_auto --output rule.csv

  # All-in-one: run SA + PC, compute joint scores
  python eval_runner.py --input input.csv --checkpoint ./videophy_2_auto --output result.csv --all

Requirements:
  - Python 3.10
  - CUDA GPU (≥16GB VRAM recommended for 7B model in bf16)
  - Model downloaded from: https://huggingface.co/videophysics/videophy_2_auto
"""

import argparse
import os
import sys
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm

from peft import LoraConfig, get_peft_model
from transformers.models.llama.tokenization_llama import LlamaTokenizer
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor
from template import PROMPT_SA, PROMPT_PHYSICS, PROMPT_RULE


# ---------------------------------------------------------------------------
#  Model loading (once, shared across tasks)
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, lora_ckpt: str = None):
    """Load mPLUG-Owl-Video + optional LoRA adapter. Returns (model, processor, tokenizer)."""
    tokenizer = LlamaTokenizer.from_pretrained(checkpoint_path)
    image_processor = MplugOwlImageProcessor.from_pretrained(checkpoint_path)
    processor = MplugOwlProcessor(image_processor, tokenizer)

    model = MplugOwlForConditionalGeneration.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cpu"},
    )

    if lora_ckpt:
        peft_config = LoraConfig(
            target_modules=r".*language_model.*\.(q_proj|v_proj|k_proj|o_proj|gate_proj|down_proj|up_proj)",
            inference_mode=True,
            r=32,
            lora_alpha=32,
            lora_dropout=0.05,
        )
        model = get_peft_model(model, peft_config)
        ckpt = torch.load(lora_ckpt, map_location="cpu")
        try:
            model.load_state_dict(ckpt)
        except RuntimeError:
            # Handle transformer layer name mismatch
            import re
            from collections import defaultdict
            new_ckpt = defaultdict()
            pattern = re.compile(r".*language_model.*\.(q_proj|v_proj|k_proj|o_proj|gate_proj|down_proj|up_proj).weight")
            for k, v in ckpt.items():
                if pattern.match(k):
                    parts = k.split(".")
                    parts.insert(-1, "base_layer")
                    new_ckpt[".".join(parts)] = v
                else:
                    new_ckpt[k] = v
            model.load_state_dict(new_ckpt)

    model = model.to("cuda").to(torch.bfloat16)
    model.eval()
    return model, processor, tokenizer


# ---------------------------------------------------------------------------
#  Parsing helpers
# ---------------------------------------------------------------------------

NUM_MAP = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
}


def parse_score(raw_output: str, task: str) -> int:
    """Extract numeric score from model's text output."""
    output_lower = raw_output.lower().strip()
    for word, val in NUM_MAP.items():
        if word in output_lower:
            return val
    # Fallback: extract first digit
    digits = "".join(c for c in output_lower if c.isdigit())
    if digits and int(digits) in range(6):
        return int(digits)
    print(f"  [WARN] Could not parse '{raw_output[:80]}…' → defaulting to 0")
    return 0


# ---------------------------------------------------------------------------
#  Core inference
# ---------------------------------------------------------------------------

def run_inference(model, processor, tokenizer, df: pd.DataFrame,
                  task: str, num_frames: int = 32, batch_size: int = 1) -> pd.DataFrame:
    """Run inference for a single task on the given dataframe. Returns df with 'score' column."""

    generate_kwargs = {
        "do_sample": False,
        "top_k": 1,
        "temperature": 0.001,
        "max_length": 256,
    }

    scores = []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  [{task.upper()}]"):
            videopath = row["videopath"]

            if task == "sa":
                prompt = PROMPT_SA.format(caption=row["caption"])
            elif task == "pc":
                prompt = PROMPT_PHYSICS
            elif task == "rule":
                prompt = PROMPT_RULE.format(rule=row["rule"])
            else:
                raise ValueError(f"Unknown task: {task}")

            inputs = processor(
                text=[prompt], videos=[videopath],
                num_frames=num_frames, return_tensors="pt",
            )
            inputs = {k: v.bfloat16() if v.dtype == torch.float else v for k, v in inputs.items()}
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            res = model.generate(**inputs, **generate_kwargs)
            output = tokenizer.decode(res.tolist()[0], skip_special_tokens=True)
            score = parse_score(output, task)
            scores.append(score)

    df_out = df.copy()
    df_out["score"] = scores
    return df_out


# ---------------------------------------------------------------------------
#  Post-processing
# ---------------------------------------------------------------------------

def compute_joint_summary(df_sa: pd.DataFrame, df_pc: pd.DataFrame) -> pd.DataFrame:
    """Merge SA and PC scores, add joint_pass column (SA≥4 & PC≥4)."""
    merged = df_sa[["videopath", "score"]].copy()
    merged.rename(columns={"score": "sa_score"}, inplace=True)
    pc_col = df_pc[["videopath", "score"]].copy()
    pc_col.rename(columns={"score": "pc_score"}, inplace=True)
    merged = merged.merge(pc_col, on="videopath", how="inner")

    # Bring back caption if present
    if "caption" in df_sa.columns:
        merged.insert(1, "caption", df_sa["caption"])

    merged["joint_pass"] = (merged["sa_score"] >= 4) & (merged["pc_score"] >= 4)
    return merged


def print_summary(df: pd.DataFrame, label: str):
    """Print human-readable summary statistics."""
    if "score" not in df.columns:
        return
    scores = df["score"].dropna()
    if len(scores) == 0:
        return
    print(f"\n  [{label}] n={len(scores)}  "
          f"mean={scores.mean():.2f}  "
          f"med={scores.median():.0f}  "
          f"dist={dict(scores.value_counts().sort_index())}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="VideoPhy-2 AutoEval — One-Click Video Evaluation Runner"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input CSV with columns: videopath[, caption][, rule]")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to downloaded videophy_2_auto model directory")
    parser.add_argument("--lora_ckpt", type=str, default=None,
                        help="Optional path to LoRA adapter .bin file")
    parser.add_argument("--output", type=str, required=True,
                        help="Output CSV path (or prefix when --all is used)")
    parser.add_argument("--task", type=str, choices=["sa", "pc", "rule"],
                        help="Single task to run")
    parser.add_argument("--all", action="store_true",
                        help="Run SA + PC (and rule if column present), then compute joint scores")
    parser.add_argument("--num_frames", type=int, default=32,
                        help="Frames sampled per video (default: 32)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (default: 1)")
    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────
    if not args.all and not args.task:
        parser.error("Specify --task or --all")
    if args.all and args.task:
        parser.error("Use --task OR --all, not both")

    checkpoint = os.path.abspath(args.checkpoint)
    if not os.path.isdir(checkpoint):
        sys.exit(f"Checkpoint directory not found: {checkpoint}\n"
                 f"Download: git clone https://huggingface.co/videophysics/videophy_2_auto")

    df = pd.read_csv(args.input)
    if "videopath" not in df.columns:
        sys.exit("Input CSV must have a 'videopath' column")

    print(f"Loaded {len(df)} videos from {args.input}")

    # ── Load model (once) ─────────────────────────────────────────
    model, processor, tokenizer = load_model(checkpoint, args.lora_ckpt)
    print("Model loaded.\n")

    # ── Run ───────────────────────────────────────────────────────
    if args.all:
        # --- SA ---
        if "caption" not in df.columns:
            sys.exit("--all requires 'caption' column for SA task")
        print("=== Semantic Adherence (SA) ===")
        df_sa = run_inference(model, processor, tokenizer, df.copy(), task="sa",
                              num_frames=args.num_frames)
        print_summary(df_sa, "SA")

        # --- PC ---
        print("\n=== Physical Commonsense (PC) ===")
        df_pc = run_inference(model, processor, tokenizer, df.copy(), task="pc",
                              num_frames=args.num_frames)
        print_summary(df_pc, "PC")

        # --- Rule (optional) ---
        df_rule = None
        if "rule" in df.columns:
            print("\n=== Physical Rule ===")
            df_rule = run_inference(model, processor, tokenizer, df.copy(), task="rule",
                                    num_frames=args.num_frames)
            print_summary(df_rule, "Rule")

        # --- Joint ---
        merged = compute_joint_summary(df_sa, df_pc)
        joint_rate = merged["joint_pass"].mean() * 100
        print(f"\n=== Joint Score (SA≥4 & PC≥4) ===")
        print(f"  Joint pass rate: {joint_rate:.1f}% ({merged['joint_pass'].sum()}/{len(merged)})")

        # Write output
        out_base = os.path.splitext(args.output)[0]
        ext = os.path.splitext(args.output)[1] or ".csv"

        df_sa.to_csv(f"{out_base}_sa{ext}", index=False)
        df_pc.to_csv(f"{out_base}_pc{ext}", index=False)
        merged.to_csv(f"{out_base}_joint{ext}", index=False)
        if df_rule is not None:
            df_rule.to_csv(f"{out_base}_rule{ext}", index=False)
        print(f"\nResults written to: {out_base}_sa{ext}, {out_base}_pc{ext}, {out_base}_joint{ext}")

    else:
        # Single task
        task = args.task
        if task == "sa" and "caption" not in df.columns:
            sys.exit("SA task requires 'caption' column")
        if task == "rule" and "rule" not in df.columns:
            sys.exit("Rule task requires 'rule' column")

        print(f"=== Running {task.upper()} ===")
        df_out = run_inference(model, processor, tokenizer, df, task=task,
                               num_frames=args.num_frames)
        print_summary(df_out, task.upper())
        df_out.to_csv(args.output, index=False)
        print(f"\nResults written to: {args.output}")


if __name__ == "__main__":
    main()
