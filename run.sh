#!/usr/bin/env bash

source .lora-venv/bin/activate
python -m lora_trainer.run \
  --base stabilityai/stable-diffusion-xl-base-1.0 \
  --data ./_sample/data \
  --ann ./_sample/train_annotations.jsonl \
  --out ./_out \
  --steps 200 \
  --rank 12 \
  --alpha 12 \
  --precision fp16
