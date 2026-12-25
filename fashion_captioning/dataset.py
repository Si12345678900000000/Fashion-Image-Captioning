import os
import re
import h5py
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import kagglehub

from .object_tags import inject_object_tags, get_category, extract_object_tags


class FashionGenDataset(Dataset):
    def __init__(
        self,
        processor,
        max_samples=None,
        categories=None,
        use_object_tags=True,
        max_length=48,
        split="validation",
        test_split=0.0,
        seed=42,
    ):
        self.processor = processor
        self.max_length = max_length
        self.use_object_tags = use_object_tags

        dataset_path = kagglehub.dataset_download("bothin/fashiongen-validation")
        h5_path = os.path.join(dataset_path, "fashiongen_256_256_validation.h5")

        h5_file = h5py.File(h5_path, "r")
        images = h5_file["input_image"]
        descriptions = h5_file["input_description"]

        clean_images, clean_texts = self._clean_data(images, descriptions)

        if categories:
            clean_images, clean_texts = self._filter_by_category(
                clean_images, clean_texts, categories
            )

        if max_samples and len(clean_images) > max_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(clean_images), max_samples, replace=False)
            clean_images = [clean_images[i] for i in idx]
            clean_texts = [clean_texts[i] for i in idx]

        if test_split > 0:
            split_idx = int(len(clean_images) * (1 - test_split))
            if split == "train":
                clean_images = clean_images[:split_idx]
                clean_texts = clean_texts[:split_idx]
            else:
                clean_images = clean_images[split_idx:]
                clean_texts = clean_texts[split_idx:]

        self.images = clean_images
        self.texts = clean_texts

    def _clean_data(self, images, descriptions):
        clean_images = []
        clean_texts = []
        for i in range(len(images)):
            text = descriptions[i]
            if isinstance(text, bytes):
                text = text.decode("utf-8", errors="ignore")
            elif isinstance(text, np.ndarray):
                text = " ".join(str(x) for x in text.flatten())
            else:
                text = str(text)

            text = self._clean_caption(text)
            if len(text) < 2:
                continue

            clean_images.append(images[i])
            clean_texts.append(text)

        return clean_images, clean_texts

    def _clean_caption(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9 ]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _filter_by_category(self, images, texts, categories):
        filtered_images, filtered_texts = [], []
        for img, txt in zip(images, texts):
            cat = get_category(txt)
            if cat in categories:
                filtered_images.append(img)
                filtered_texts.append(txt)
        return filtered_images, filtered_texts

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx]).convert("RGB")
        text = self.texts[idx]

        if self.use_object_tags:
            text = inject_object_tags(text)

        encoding = self.processor(
            images=image,
            text=text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}

        labels = encoding["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        encoding["labels"] = labels

        return encoding
