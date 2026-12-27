"""Optional offline multimodal critique. Load only local, authorized weights."""
from pathlib import Path


def parse(text):
    label = text.strip().upper()
    if label not in {"CLEAR","CAUTION","UNKNOWN"}:
        return "UNKNOWN"
    return label


class Vision:
    def __init__(self, directory):
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch
        path = str(Path(directory).resolve(strict=True))
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(path,local_files_only=True)
        self.net = Qwen3VLForConditionalGeneration.from_pretrained(
            path,local_files_only=True,device_map="auto",dtype="auto",use_safetensors=True).eval()

    def __call__(self, image, speed):
        messages = [{"role":"user","content":[
            {"type":"image","image":image},
            {"type":"text","text":f"Simulated front camera. Speed {speed:.1f} m/s. "
             "Is there a nearby obstacle in or entering the current lane? "
             "Answer only CAUTION if yes, CLEAR if no, UNKNOWN if uncertain."}]}]
        x = self.proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(self.net.device)
        with self.torch.inference_mode():
            out = self.net.generate(**x, max_new_tokens=8,do_sample=False)
        tail = out[:,x["input_ids"].shape[1]:]
        return parse(self.proc.batch_decode(tail,skip_special_tokens=True)[0])
