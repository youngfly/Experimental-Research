"""Switchable pose-fusion training entry point for the PosFusion (Wan) pipeline.

Provides two pose-conditioned fusion strategies as SEPARATE, non-mixed modules
inside `human_fusion_net.py`, switchable via `--fusion_mode`:
  * gated      -> Pose-Gated Latent Fusion (FusionModel3, the default / baseline)
  * deformable  -> Deformable Cross-Attention Fusion (FusionModel2, pure-PyTorch, no mmcv)

This script is the single place where you freely switch between them, so the
proven gated baseline is never touched unless you explicitly opt in.

Usage:
    # 1) Pre-extract latents (same as the original pipeline)
    python train_switchable.py --task data_process \
        --dataset_path <data> --text_encoder_path <...> --vae_path <...> ...

    # 2a) Train with the DEFAULT gated fusion (identical to human_t2v.py train)
    python train_switchable.py --task train --fusion_mode gated \
        --dataset_path <data> --dit_path <...> --pose_path <...> ...

    # 2b) Train with the Deformable Cross-Attention fusion
    python train_switchable.py --task train --fusion_mode deformable \
        --dataset_path <data> --dit_path <...> --pose_path <...> ...
"""

import argparse
import os

import pandas as pd
import torch
import lightning as pl
from torch.utils.data import DataLoader

# Reuse the data pipeline, the pose extractor and the (now switchable) model
# from the original Wan training script.
from human_t2v import (
    LightningModelForTrain,
    LightningModelForDataProcess,
    TensorDataset,
    TextVideoDataset,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Switchable pose-fusion training for Wan (gated | deformable).")
    parser.add_argument("--task", type=str, default="train", required=True,
                        choices=["data_process", "train"])
    parser.add_argument("--dataset_path", type=str, default=None, required=True)
    parser.add_argument("--output_path", type=str, default="./outputs")
    parser.add_argument("--text_encoder_path", type=str, default=None)
    parser.add_argument("--image_encoder_path", type=str, default=None)
    parser.add_argument("--vae_path", type=str, default=None)
    parser.add_argument("--dit_path", type=str, default=None)
    parser.add_argument("--pose_path", type=str, default=None)
    parser.add_argument("--tiled", default=False, action="store_true")
    parser.add_argument("--tile_size_height", type=int, default=34)
    parser.add_argument("--tile_size_width", type=int, default=34)
    parser.add_argument("--tile_stride_height", type=int, default=18)
    parser.add_argument("--tile_stride_width", type=int, default=16)
    parser.add_argument("--steps_per_epoch", type=int, default=500)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--lora_target_modules", type=str,
                        default="q,k,v,o,ffn.0,ffn.2")
    parser.add_argument("--init_lora_weights", type=str, default="kaiming",
                        choices=["gaussian", "kaiming"])
    parser.add_argument("--training_strategy", type=str, default="auto",
                        choices=["auto", "deepspeed_stage_1",
                                 "deepspeed_stage_2", "deepspeed_stage_3"])
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=4.0)
    parser.add_argument("--use_gradient_checkpointing", default=False,
                        action="store_true")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False,
                        action="store_true")
    parser.add_argument("--train_architecture", type=str, default="lora",
                        choices=["lora", "full"])
    parser.add_argument("--pretrained_lora_path", type=str, default=None)
    parser.add_argument("--use_swanlab", default=False, action="store_true")
    parser.add_argument("--swanlab_mode", default=None)

    # --- the switch -------------------------------------------------------
    parser.add_argument(
        "--fusion_mode", type=str, default="gated",
        choices=["gated", "deformable"],
        help=("Pose-fusion strategy. "
              "`gated`      = FusionModel3 (Pose-Gated Latent Fusion, default). "
              "`deformable` = FusionModel2 (Deformable Cross-Attention)."))
    # ----------------------------------------------------------------------
    return parser.parse_args()


def data_process(args):
    dataset = TextVideoDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        max_num_frames=args.num_frames,
        frame_interval=1,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        is_i2v=args.image_encoder_path is not None,
    )
    dataloader = DataLoader(dataset, shuffle=False, batch_size=1,
                            num_workers=args.dataloader_num_workers)
    model = LightningModelForDataProcess(
        text_encoder_path=args.text_encoder_path,
        image_encoder_path=args.image_encoder_path,
        vae_path=args.vae_path,
        tiled=args.tiled,
        tile_size=(args.tile_size_height, args.tile_size_width),
        tile_stride=(args.tile_stride_height, args.tile_stride_width),
    )
    trainer = pl.Trainer(accelerator="gpu", devices="auto",
                         default_root_dir=args.output_path)
    trainer.test(model, dataloader)


def train(args):
    dataset = TensorDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        steps_per_epoch=args.steps_per_epoch,
    )
    dataloader = DataLoader(dataset, shuffle=True, batch_size=1,
                            num_workers=args.dataloader_num_workers)

    # Build the SAME model as human_t2v.train, but pass the fusion_mode switch.
    model = LightningModelForTrain(
        dit_path=args.dit_path,
        pose_path=args.pose_path,
        learning_rate=args.learning_rate,
        train_architecture=args.train_architecture,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        init_lora_weights=args.init_lora_weights,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        pretrained_lora_path=args.pretrained_lora_path,
        fusion_mode=args.fusion_mode,   # <-- the only behavioural difference
    )
    print(f"[train_switchable] fusion_mode = {args.fusion_mode} "
          f"-> {type(model.fusion_net).__name__}")

    logger = None
    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger
        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio",
                          "fusion_mode": args.fusion_mode}
        swanlab_config.update(vars(args))
        logger = [SwanLabLogger(project="wan", name="wan",
                                config=swanlab_config, mode=args.swanlab_mode,
                                logdir=os.path.join(args.output_path, "swanlog"))]

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices="auto",
        precision="bf16",
        strategy=args.training_strategy,
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(save_top_k=-1)],
        logger=logger,
    )
    trainer.fit(model, dataloader)


if __name__ == "__main__":
    args = parse_args()
    if args.task == "data_process":
        data_process(args)
    elif args.task == "train":
        train(args)
