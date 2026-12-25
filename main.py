import argparse
import sys


def cmd_train(args):
    from fashion_captioning.train import train

    train(
        output_dir=args.output_dir,
        model_name=args.model_name,
        categories=args.categories,
        max_samples=args.max_samples,
        use_object_tags=not args.no_object_tags,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        fp16=not args.no_fp16,
    )


def cmd_inference(args):
    from fashion_captioning.inference import load_model, generate_caption
    from PIL import Image

    model, processor = load_model(args.model_path)

    for img_path in args.image:
        img = Image.open(img_path).convert("RGB")
        caption = generate_caption(
            model,
            processor,
            img,
            max_length=args.max_length,
            num_beams=args.beams,
            length_penalty=args.length_penalty,
            repetition_penalty=args.repetition_penalty,
            prompt=args.prompt,
        )
        print(f"{img_path}: {caption}")


def cmd_evaluate(args):
    from fashion_captioning.inference import load_model, evaluate_bleu
    from fashion_captioning.dataset import FashionGenDataset
    from transformers import BlipProcessor

    model, processor = load_model(args.model_path)

    dataset = FashionGenDataset(
        processor=processor,
        categories=args.categories,
        use_object_tags=False,
        test_split=0.1,
        split="test",
    )

    print(f"Evaluating on {min(args.num_samples, len(dataset))} samples...")
    bleu = evaluate_bleu(model, processor, dataset, num_samples=args.num_samples)
    print(f"Average BLEU: {bleu:.4f}")


def cmd_dataset_info(args):
    from fashion_captioning.dataset import FashionGenDataset
    from transformers import BlipProcessor

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    dataset = FashionGenDataset(
        processor=processor,
        max_samples=args.max_samples,
        categories=args.categories,
        use_object_tags=False,
    )

    print(f"Total samples: {len(dataset)}")
    print(f"Categories: {args.categories or 'all'}")

    if args.show_samples and len(dataset) > 0:
        from .object_tags import extract_object_tags, get_category
        print("\nSample captions:")
        for i in range(min(args.show_samples, len(dataset))):
            text = dataset.texts[i]
            tags = extract_object_tags(text)
            cat = get_category(text)
            print(f"  [{i}] ({cat}) tags={tags}: {text[:80]}...")


def main():
    parser = argparse.ArgumentParser(
        description="Fashion Image Captioning with BLIP + OSCAR-inspired object tags"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Fine-tune BLIP on FashionGen")
    train_p.add_argument("--output-dir", default="./blip-fashion-final")
    train_p.add_argument("--model-name", default="Salesforce/blip-image-captioning-base")
    train_p.add_argument("--categories", nargs="*", default=None,
                        choices=["jeans", "clothes", "accessories"],
                        help="Filter dataset by category")
    train_p.add_argument("--max-samples", type=int, default=100000)
    train_p.add_argument("--no-object-tags", action="store_true",
                        help="Disable OSCAR-inspired object tag injection")
    train_p.add_argument("--batch-size", type=int, default=1)
    train_p.add_argument("--grad-accum", type=int, default=4)
    train_p.add_argument("--epochs", type=int, default=1)
    train_p.add_argument("--no-fp16", action="store_true")
    train_p.set_defaults(func=cmd_train)

    inf_p = sub.add_parser("inference", help="Generate captions for images")
    inf_p.add_argument("model_path", help="Path to trained model")
    inf_p.add_argument("image", nargs="+", help="Image file paths")
    inf_p.add_argument("--max-length", type=int, default=80)
    inf_p.add_argument("--beams", type=int, default=5)
    inf_p.add_argument("--length-penalty", type=float, default=1.2)
    inf_p.add_argument("--repetition-penalty", type=float, default=1.8)
    inf_p.add_argument("--prompt", default=None,
                      help="Optional prompt prefix (e.g. 'Describe all clothing items')")
    inf_p.set_defaults(func=cmd_inference)

    eval_p = sub.add_parser("evaluate", help="Evaluate BLEU score on test set")
    eval_p.add_argument("model_path", help="Path to trained model")
    eval_p.add_argument("--categories", nargs="*", default=None)
    eval_p.add_argument("--num-samples", type=int, default=100)
    eval_p.set_defaults(func=cmd_evaluate)

    info_p = sub.add_parser("dataset-info", help="Show dataset statistics")
    info_p.add_argument("--categories", nargs="*", default=None)
    info_p.add_argument("--max-samples", type=int, default=None)
    info_p.add_argument("--show-samples", type=int, default=5)
    info_p.set_defaults(func=cmd_dataset_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
