"""Shared helpers for the vision-language experiments."""
import re

import torch

CLIP_ID = 'flaviagiammarino/pubmed-clip-vit-base-patch32'
LLAMA_ID = 'unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit'


class Llama:
    """Llama 3.2 Vision Instruct with greedy decoding; returns only the newly generated text."""

    def __init__(self, model_id=LLAMA_ID):
        from transformers import AutoProcessor, MllamaForConditionalGeneration
        self.model = MllamaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map='auto').eval()
        self.proc = AutoProcessor.from_pretrained(model_id)

    def ask(self, img, text, max_new_tokens=200):
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        x = self.proc(img, prompt, add_special_tokens=False, return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            y = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.decode(y[0, x['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def yes_no(ans):
    """First Yes or No in the opening 80 characters (handles '**Answer: No**'); None if neither."""
    m = re.search(r'\b(yes|no)\b', ans.strip().lower()[:80])
    if not m:
        return None
    return 1 if m.group(1) == 'yes' else 0


def load_pdf_chunks(path, size=800, overlap=100):
    """Whole text of a PDF and overlapping character chunks of it."""
    from pypdf import PdfReader
    text = '\n'.join((p.extract_text() or '') for p in PdfReader(path).pages)
    text = re.sub(r'\s+', ' ', text)
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += size - overlap
    return text, chunks
