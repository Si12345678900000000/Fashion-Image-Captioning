import os
import sys
import numpy as np
from PIL import Image, ImageDraw
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fashion_captioning.object_tags import (
    extract_object_tags, extract_attributes, get_category,
    inject_object_tags, FASHION_OBJECT_TAGS, COLOR_HEX,
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")


def _load_gallery_image(item):
    """Handle various Gallery output formats and return a PIL Image."""
    # Gallery sends (filepath_or_array, caption) tuples
    if isinstance(item, (list, tuple)) and len(item) >= 1:
        item = item[0]
    # Dict-like with "image" or "path" key
    if hasattr(item, "get"):
        if "image" in item:
            item = item["image"]
        if hasattr(item, "get") and "path" in item:
            item = item["path"]
    if isinstance(item, str):
        return Image.open(item).convert("RGB")
    if isinstance(item, np.ndarray):
        return Image.fromarray(item).convert("RGB")
    return Image.fromarray(np.array(item)).convert("RGB")

processor = None
model = None
if os.path.exists(MODEL_PATH) and os.path.exists(os.path.join(MODEL_PATH, "pytorch_model.bin")):
    processor = BlipProcessor.from_pretrained(MODEL_PATH)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_PATH)


def predict_single(image, max_length, num_beams, length_penalty, repetition_penalty, use_object_tags):
    if model is None:
        return "Model not found", "", "", "", "", "", None, ""
    if image is None:
        return "", "", "", "", "", "", None, ""

    img = Image.fromarray(image).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    out = model.generate(
        **inputs,
        max_length=int(max_length), num_beams=int(num_beams),
        length_penalty=length_penalty, repetition_penalty=repetition_penalty,
        early_stopping=True,
    )
    caption = processor.decode(out[0], skip_special_tokens=True)

    tags = extract_object_tags(caption)
    attrs = extract_attributes(caption)
    cat = get_category(caption)
    injected = inject_object_tags(caption) if use_object_tags else caption

    tag_str = ", ".join(tags) if tags else "(none)"
    color_str = ", ".join(attrs["colors"]) if attrs["colors"] else "(none)"
    pattern_str = ", ".join(attrs["patterns"]) if attrs["patterns"] else "(none)"
    material_str = ", ".join(attrs["materials"]) if attrs["materials"] else "(none)"

    return caption, tag_str, color_str, pattern_str, material_str, cat, img, injected


def predict_batch(images, max_length, num_beams, length_penalty, repetition_penalty):
    if model is None:
        return [], ""
    if not images:
        return [], ""

    results = []
    for i, item in enumerate(images):
        img = _load_gallery_image(item)
        inputs = processor(images=img, return_tensors="pt")
        out = model.generate(
            **inputs,
            max_length=int(max_length), num_beams=int(num_beams),
            length_penalty=length_penalty, repetition_penalty=repetition_penalty,
            early_stopping=True,
        )
        caption = processor.decode(out[0], skip_special_tokens=True)
        tags = extract_object_tags(caption)
        attrs = extract_attributes(caption)
        cat = get_category(caption)
        results.append({
            "Image": f"#{i+1}", "Caption": caption,
            "Items": ", ".join(tags) if tags else "(none)",
            "Colors": ", ".join(attrs["colors"]) if attrs["colors"] else "(none)",
            "Category": cat,
        })

    md = "| # | Caption | Items | Colors | Category |\n|---|---|---|---|---|\n"
    for r in results:
        md += f"| {r['Image']} | {r['Caption']} | {r['Items']} | {r['Colors']} | {r['Category']} |\n"

    return results, md


def load_sample(path):
    return np.array(Image.open(path))


SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
SAMPLE_FILES = {
    "Chess Piece": os.path.join(SAMPLES_DIR, "chess_piece_with_sun.jpg"),
    "Blue Box": os.path.join(SAMPLES_DIR, "blue_box_with_smiling_face.jpg"),
    "Red Pyramid": os.path.join(SAMPLES_DIR, "red_pyramid.jpg"),
    "Black & White House": os.path.join(SAMPLES_DIR, "black_and_white_house.jpg"),
    "Brown Bag": os.path.join(SAMPLES_DIR, "brown_bag_with_arrow.jpg"),
}

CATEGORY_COLORS = {
    "jeans": "#3b82f6",
    "clothes": "#10b981",
    "accessories": "#f59e0b",
}


def build_ui():
    with gr.Blocks(title="Fashion Image Captioning", css="""
        footer {display:none !important}
        .category-badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-weight: bold; font-size: 0.85em; }
        .badge-jeans { background: #dbeafe; color: #1d4ed8; }
        .badge-clothes { background: #d1fae5; color: #047857; }
        .badge-accessories { background: #fef3c7; color: #b45309; }
        .color-swatch { display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin-right: 4px; vertical-align: middle; border: 1px solid #ccc; }
    """) as ui:
        gr.Markdown(
            """# Fashion Image Captioning
            BLIP model + OSCAR-inspired object tags — detects **jeans**, **clothes**, **accessories**, colors, patterns & materials
            """
        )

        with gr.Tabs():
            with gr.TabItem("Single Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Upload or Capture", type="numpy", height=380,
                            sources=["upload", "webcam", "clipboard"],
                        )
                        with gr.Accordion("Generation Parameters", open=False):
                            max_length = gr.Slider(20, 120, value=60, step=5, label="Max Length")
                            num_beams = gr.Slider(1, 10, value=5, step=1, label="Beams")
                            length_penalty = gr.Slider(0.5, 3.0, value=1.2, step=0.1, label="Length Penalty")
                            repetition_penalty = gr.Slider(1.0, 3.0, value=1.8, step=0.1, label="Repetition Penalty")
                            use_tags = gr.Checkbox(value=True, label="Inject Object Tags (OSCAR-style)")

                        submit_btn = gr.Button("Generate Caption", variant="primary", size="lg")

                        gr.Markdown("### Sample Images")
                        with gr.Row():
                            for label in SAMPLE_FILES:
                                btn = gr.Button(label, size="sm", min_width=100)
                                btn.click(
                                    fn=lambda p=SAMPLE_FILES[label]: load_sample(p),
                                    inputs=[], outputs=[image_input],
                                )

                    with gr.Column(scale=1):
                        image_output = gr.Image(label="Input Image", height=380)
                        caption_out = gr.Textbox(label="Generated Caption", lines=2)
                        with gr.Row():
                            tags_out = gr.Textbox(label="Detected Items", lines=1, scale=2)
                            category_out = gr.Textbox(label="Category", lines=1, scale=1)
                        with gr.Row():
                            color_out = gr.Textbox(label="Colors", lines=1, scale=1)
                            pattern_out = gr.Textbox(label="Patterns", lines=1, scale=1)
                            material_out = gr.Textbox(label="Materials", lines=1, scale=1)
                        injected_out = gr.Textbox(label="With Object Tags (OSCAR style)", lines=2)

                submit_btn.click(
                    fn=predict_single,
                    inputs=[image_input, max_length, num_beams, length_penalty, repetition_penalty, use_tags],
                    outputs=[caption_out, tags_out, color_out, pattern_out, material_out, category_out, image_output, injected_out],
                )

                image_input.change(
                    fn=predict_single,
                    inputs=[image_input, max_length, num_beams, length_penalty, repetition_penalty, use_tags],
                    outputs=[caption_out, tags_out, color_out, pattern_out, material_out, category_out, image_output, injected_out],
                    queue=False,
                )

            with gr.TabItem("Batch Processing"):
                gr.Markdown("Upload multiple fashion images to generate captions for all at once.")
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_input = gr.Gallery(label="Upload Images", columns=3, height=400, object_fit="contain")
                        with gr.Accordion("Generation Parameters", open=False):
                            b_max_length = gr.Slider(20, 120, value=60, step=5, label="Max Length")
                            b_beams = gr.Slider(1, 10, value=5, step=1, label="Beams")
                            b_len_pen = gr.Slider(0.5, 3.0, value=1.2, step=0.1, label="Length Penalty")
                            b_rep_pen = gr.Slider(1.0, 3.0, value=1.8, step=0.1, label="Repetition Penalty")
                        batch_btn = gr.Button("Generate All", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        batch_output = gr.Dataframe(
                            label="Results",
                            headers=["Image", "Caption", "Items", "Colors", "Category"],
                            datatype=["str", "str", "str", "str", "str"],
                            col_count=(5, "fixed"),
                        )
                        batch_md = gr.Markdown("Results will appear here")

                batch_btn.click(
                    fn=predict_batch,
                    inputs=[batch_input, b_max_length, b_beams, b_len_pen, b_rep_pen],
                    outputs=[batch_output, batch_md],
                )

        gr.Markdown(
            """---
            **Categories:**  <span class="category-badge badge-jeans">jeans</span>
            <span class="category-badge badge-clothes">clothes</span>
            <span class="category-badge badge-accessories">accessories</span>

            **Colors, patterns & materials** are detected automatically from the generated caption.
            """
        )

    return ui


if __name__ == "__main__":
    if model is None:
        print("ERROR: Model not found in model_cache/")
        print("Run: python main.py inference model_cache test.jpg")
        sys.exit(1)
    ui = build_ui()
    ui.launch(share=False, server_name="127.0.0.1", server_port=7864, theme=gr.themes.Soft(), show_error=True)
