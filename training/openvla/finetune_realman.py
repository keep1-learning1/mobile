"""
Single-GPU LoRA fine-tuning of OpenVLA on RealMan HDF5 episodes.

Usage:
  .venv_openvla/bin/python training/openvla/finetune_realman.py

Key settings (edit constants below or override via CLI):
  --data-dir        : Path to HDF5 episode directory
  --run-dir         : Where to save checkpoints and stats
  --batch-size      : Per-GPU batch size (4 fits 24GB VRAM with LoRA bf16)
  --max-steps       : Total training steps
  --learning-rate   : LoRA learning rate
  --image-aug       : Enable image augmentation (critical for small datasets)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import tqdm
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor
from transformers import AutoConfig, AutoImageProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

# Add openvla repo to path
_OPENVLA_ROOT = Path(__file__).resolve().parent
if str(_OPENVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(_OPENVLA_ROOT))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer

from realman_dataset import RealManDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune OpenVLA on RealMan data")
    parser.add_argument("--vla-path", default="openvla/openvla-7b")
    parser.add_argument("--data-dir", default="collected_data")
    parser.add_argument("--run-dir", default="training/checkpoints/openvla_realman_delta")
    parser.add_argument("--stats-path", default="training/checkpoints/openvla_realman_delta/action_stats.json")
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument(
        "--action-mode",
        default="delta_joint",
        choices=["absolute", "delta_joint", "command_delta"],
        help=(
            "delta_joint: action[t+1]-qpos[t] + gripper absolute; "
            "command_delta: action[t+1]-action[t] + gripper absolute; "
            "absolute: full absolute action"
        ),
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=1,
        help="Predict action[t+horizon] from image[t]; use >1 to make command deltas less tiny.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--save-steps", type=int, default=2500)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--grad-accumulation-steps", type=int, default=2, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--image-aug", action="store_true", default=True)
    parser.add_argument("--no-image-aug", action="store_false", dest="image_aug")
    parser.add_argument("--num-workers", type=int, default=0, help="Set to 0; HDF5 does not support multi-process reads")
    parser.add_argument("--log-freq", type=int, default=20)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU required!"
    device = torch.device("cuda")
    torch.cuda.empty_cache()

    print(f"[Config] {args}")

    # Register OpenVLA HF classes
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load processor and model
    print("[Setup] Loading processor and model...")
    processor = AutoProcessor.from_pretrained(args.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        args.vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)

    # Enable gradient checkpointing to save VRAM
    vla.gradient_checkpointing_enable()
    print("[Setup] Gradient checkpointing enabled")

    # Wrap with LoRA
    print("[Setup] Applying LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=min(args.lora_rank, 16),
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        init_lora_weights="gaussian",
    )
    vla = get_peft_model(vla, lora_config)
    vla.print_trainable_parameters()

    # Create action tokenizer and dataset
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    dataset = RealManDataset(
        data_dir=args.data_dir,
        action_tokenizer=action_tokenizer,
        base_tokenizer=processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        task=args.task,
        stats_path=args.stats_path,
        action_mode=args.action_mode,
        action_horizon=args.action_horizon,
    )

    # Create run directory
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save dataset statistics for inference
    stats_file = run_dir / "dataset_statistics.json"
    stats_data = {}
    for ds_name, ds_stats in dataset.dataset_statistics.items():
        stats_data[ds_name] = {
            "action": {
                "q01": ds_stats["action"]["q01"].tolist(),
                "q99": ds_stats["action"]["q99"].tolist(),
            }
        }
    with open(stats_file, "w") as f:
        json.dump(stats_data, f)
    print(f"[Setup] Saved dataset statistics to {stats_file}")

    # DataLoader
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
    )

    # Optimizer
    trainable_params = [p for p in vla.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate)

    # Training state
    recent_losses = deque(maxlen=args.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=args.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=args.grad_accumulation_steps)

    vla.train()
    optimizer.zero_grad()
    gradient_step_idx = 0
    data_iter = iter(dataloader)

    print(f"[Training] Starting {args.max_steps} steps, batch_size={args.batch_size}")
    progress = tqdm.tqdm(total=args.max_steps, desc="Training")

    while gradient_step_idx < args.max_steps:
        # Get next batch; restart iterator when epoch ends
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
            print(f"[Training] New epoch, step={gradient_step_idx}")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            output: CausalLMOutputWithPast = vla(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device),
                labels=batch["labels"].to(device),
            )
            loss = output.loss

        normalized_loss = loss / args.grad_accumulation_steps
        normalized_loss.backward()

        # Action accuracy and L1 loss (compute only at log intervals to save time)
        if gradient_step_idx % args.log_freq == 0:
            with torch.no_grad():
                _vla = vla.module if hasattr(vla, 'module') else vla
                n_patches = _vla.vision_backbone.featurizer.patch_embed.num_patches
                action_logits = output.logits[:, n_patches:-1]
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = action_gt > action_tokenizer.action_token_begin_idx

                correct_preds = (action_preds == action_gt) & mask
                action_accuracy = correct_preds.sum().float() / mask.sum().float().clamp(min=1)

                continuous_actions_pred = torch.tensor(
                    action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
                )
                continuous_actions_gt = torch.tensor(
                    action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
                )
                action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred, continuous_actions_gt)

            recent_action_accuracies.append(action_accuracy.item())
            recent_l1_losses.append(action_l1_loss.item())

        recent_losses.append(loss.item())

        # Optimizer step
        if (gradient_step_idx + 1) % args.grad_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        # Logging
        if gradient_step_idx % args.log_freq == 0:
            avg_loss = sum(recent_losses) / max(1, len(recent_losses))
            avg_acc = sum(recent_action_accuracies) / max(1, len(recent_action_accuracies))
            avg_l1 = sum(recent_l1_losses) / max(1, len(recent_l1_losses))
            progress.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "acc": f"{avg_acc:.3f}",
                "l1": f"{avg_l1:.4f}",
            })

        # Checkpoint (save LoRA adapter only, merge at final)
        if gradient_step_idx > 0 and gradient_step_idx % args.save_steps == 0:
            checkpoint_dir = run_dir / f"checkpoint-{gradient_step_idx}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[Checkpoint] Step {gradient_step_idx} -> {checkpoint_dir}")

            # Save LoRA adapter only (~100MB, no full model merge)
            vla.save_pretrained(checkpoint_dir)
            processor.save_pretrained(checkpoint_dir)
            with open(checkpoint_dir / "dataset_statistics.json", "w") as f:
                json.dump(stats_data, f)

        gradient_step_idx += 1
        progress.update(1)

    progress.close()

    # Final merge: load final LoRA adapter and merge into full model
    print("[Training] Merging final LoRA into full model...")
    final_adapter_dir = run_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    vla.save_pretrained(final_adapter_dir)

    base_vla = AutoModelForVision2Seq.from_pretrained(
        args.vla_path, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, trust_remote_code=True,
    )
    merged_vla = PeftModel.from_pretrained(base_vla, final_adapter_dir)
    merged_vla = merged_vla.merge_and_unload()

    final_dir = run_dir / "merged"
    final_dir.mkdir(parents=True, exist_ok=True)
    merged_vla.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    with open(final_dir / "dataset_statistics.json", "w") as f:
        json.dump(stats_data, f)
    print(f"[Training] Done! Final model at {final_dir}")


if __name__ == "__main__":
    main()
