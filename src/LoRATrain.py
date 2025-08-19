import os, json, subprocess, sys, time

class LoRATrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model": ("STRING", {"default": "stabilityai/stable-diffusion-xl-base-1.0"}),
                "dataset_path": ("STRING", {}),
                "annotations": ("STRING", {}),
                "rank": ("INT", {"default": 12, "min": 1, "max": 128}),
                "alpha": ("INT", {"default": 12, "min": 1, "max": 128}),
                "lr_unet": ("FLOAT", {"default": 5e-5, "min": 1e-6, "max": 1e-3}),
                "lr_te": ("FLOAT", {"default": 1e-5, "min": 1e-6, "max": 1e-3}),
                "steps": ("INT", {"default": 8000, "min": 500, "max": 200000}),
                "batch": ("INT", {"default": 2, "min": 1, "max": 16}),
                "max_res": ("INT", {"default": 1024, "min": 512, "max": 1536}),
                "precision": (["fp16","bf16","fp32"],),
                "output_dir": ("STRING", {"default": "training_outputs/mccay_lora"}),
            }
        }
    RETURN_TYPES = ("STRING","STRING","STRING",)
    RETURN_NAMES = ("lora_path","train_log","last_checkpoint",)
    FUNCTION = "train"
    CATEGORY = "LoRA/03 Train"

    def train(self, base_model, dataset_path, annotations, rank, alpha, lr_unet, lr_te, steps, batch, max_res, precision, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        # Here you can either:
        # (A) call a bundled python trainer script (diffusers+peft) via subprocess
        # (B) inline the training loop (long for this snippet)
        cmd = [
            sys.executable, "-u", "-m", "lora_trainer.run",
            "--base", base_model,
            "--data", dataset_path,
            "--ann", annotations,
            "--rank", str(rank),
            "--alpha", str(alpha),
            "--lr_unet", str(lr_unet),
            "--lr_te", str(lr_te),
            "--steps", str(steps),
            "--batch", str(batch),
            "--max_res", str(max_res),
            "--precision", precision,
            "--out", output_dir,
        ]
        log_path = os.path.join(output_dir, "train.log")
        with open(log_path, "a") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            proc.wait()
        # Assume the runner writes 'last.safetensors' and 'checkpoint-latest'
        lora_path = os.path.join(output_dir, "last.safetensors")
        ckpt = os.path.join(output_dir, "checkpoint-latest")
        return (lora_path, log_path, ckpt)
