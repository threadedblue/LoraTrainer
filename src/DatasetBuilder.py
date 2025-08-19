import os, json, glob
from PIL import Image
import numpy as np

class DatasetBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_dir": ("STRING", {"multiline": False}),
                "size": ("INT", {"default": 1024, "min": 256, "max": 2048}),
                "crop_mode": (["center","random"],),
                "normalize": ("BOOL", {"default": True}),
                "palette_reduce": ("INT", {"default": 0, "min": 0, "max": 64}),
                "out_dir": ("STRING", {"default": "training_data/mccay"}),
            }
        }
    RETURN_TYPES = ("STRING","INT",)
    RETURN_NAMES = ("dataset_path","samples_count",)
    FUNCTION = "build"
    CATEGORY = "LoRA/01 Dataset"

    def build(self, image_dir, size, crop_mode, normalize, palette_reduce, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        paths = sorted(sum([glob.glob(os.path.join(image_dir, ext)) for ext in ("*.png","*.jpg","*.jpeg","*.webp")], []))
        count = 0
        for p in paths:
            img = Image.open(p).convert("RGB")
            # simple center/random crop to square
            w,h = img.size
            s = min(w,h)
            if crop_mode == "center":
                left = (w - s)//2; top = (h - s)//2
            else:
                left = np.random.randint(0, w - s + 1); top = np.random.randint(0, h - s + 1)
            img = img.crop((left, top, left+s, top+s)).resize((size,size), Image.BICUBIC)
            if normalize:
                arr = np.asarray(img).astype(np.float32)
                arr = np.clip((arr - arr.mean()) / (arr.std() + 1e-6) * 40 + 128, 0, 255).astype(np.uint8)
                img = Image.fromarray(arr)
            if palette_reduce and palette_reduce > 1:
                img = img.convert("P", palette=Image.Palette.ADAPTIVE, colors=palette_reduce).convert("RGB")
            img.save(os.path.join(out_dir, f"{count:06d}.png"), optimize=True)
            count += 1
        meta = {"num_samples": count, "size": size}
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        return (out_dir, count)
