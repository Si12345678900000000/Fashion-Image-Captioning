import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from .object_tags import get_category, inject_object_tags
from .dataset import FashionGenDataset


def generate_caption(
    model,
    processor,
    image,
    max_length=80,
    num_beams=5,
    length_penalty=1.2,
    repetition_penalty=1.8,
    no_repeat_ngram_size=3,
    temperature=0.9,
    top_p=0.95,
    prompt=None,
):
    inputs = processor(images=image, return_tensors="pt").to(model.device)

    if prompt:
        inputs = processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            temperature=temperature,
            top_p=top_p,
            early_stopping=True,
        )

    caption = processor.decode(generated_ids[0], skip_special_tokens=True)
    return caption.strip()


def evaluate_bleu(model, processor, dataset, num_samples=100):
    smooth = SmoothingFunction().method1
    scores = []

    for i in range(min(num_samples, len(dataset))):
        img = Image.fromarray(dataset.images[i]).convert("RGB")
        reference = dataset.texts[i]

        caption = generate_caption(model, processor, img)

        score = sentence_bleu(
            [reference.split()],
            caption.lower().split(),
            smoothing_function=smooth,
        )
        scores.append(score)

    avg = sum(scores) / len(scores) if scores else 0
    return avg


def load_model(model_path):
    processor = BlipProcessor.from_pretrained(model_path)
    model = BlipForConditionalGeneration.from_pretrained(model_path)
    return model, processor
