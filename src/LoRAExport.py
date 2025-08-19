import os, json, shutil, time

class LoRAExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_path": ("STRING", {}),
                "name": ("STRING", {"default": "mccay_style"}),
                "trigger_token": ("STRING", {"default": "mccaystyle"}),
                "notes": ("STRING", {"default": ""}),
                "dest_dir": ("STRING", {"default": "ComfyUI/models/loras"}),
            }
        }
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("installed_path",)
    FUNCTION = "export"
    CATEGORY = "LoRA/99 Export"

    def export(self, lora_path, name, trigger_token, notes, dest_dir):
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{name}.safetensors")
        shutil.copy2(lora_path, dest)
        card = {
            "name": name,
            "trigger": trigger_token,
            "created": int(time.time()),
            "notes": notes
        }
        with open(os.path.join(dest_dir, f"{name}.json"), "w") as f:
            json.dump(card, f, indent=2)
        return (dest,)
