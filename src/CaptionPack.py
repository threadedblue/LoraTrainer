import os, json, glob

class CaptionPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dataset_path": ("STRING", {}),
                "trigger_token": ("STRING", {"default": "mccaystyle"}),
                "style_tags": ("STRING", {"default": "pen-and-ink, early 1900s newspaper comic, crosshatching, flat spot colors, art nouveau"}),
                "dropout": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.5}),
            }
        }
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("annotations",)
    FUNCTION = "pack"
    CATEGORY = "LoRA/02 Captions"

    def pack(self, dataset_path, trigger_token, style_tags, dropout):
        ann_path = os.path.join(dataset_path, "train_annotations.jsonl")
        images = sorted(glob.glob(os.path.join(dataset_path, "*.png")))
        tags = [t.strip() for t in style_tags.split(",") if t.strip()]
        with open(ann_path, "w") as out:
            for img in images:
                caption = ", ".join([trigger_token] + tags)
                out.write(json.dumps({"file": os.path.basename(img), "text": caption}) + "\n")
        return (ann_path,)
