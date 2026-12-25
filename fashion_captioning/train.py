from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    TrainingArguments,
    Trainer,
)

from .dataset import FashionGenDataset


def train(
    output_dir="./blip-fashion-final",
    model_name="Salesforce/blip-image-captioning-base",
    categories=None,
    max_samples=100000,
    use_object_tags=True,
    batch_size=1,
    grad_accum=4,
    epochs=1,
    logging_steps=50,
    save_steps=1000,
    fp16=True,
):
    print(f"Loading model: {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)

    print(f"Loading FashionGen dataset (categories={categories}, samples={max_samples})")
    train_dataset = FashionGenDataset(
        processor=processor,
        max_samples=max_samples,
        categories=categories,
        use_object_tags=use_object_tags,
        max_length=48,
    )

    print(f"Train samples: {len(train_dataset)}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=2,
        remove_unused_columns=False,
        fp16=fp16,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    trainer.train()

    print(f"Saving model to {output_dir}")
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

    return model, processor
