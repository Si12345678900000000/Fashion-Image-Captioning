import sys, os, time

log_file = r"C:\Users\Maxim\Desktop\AL_MAX\Fashion Image Captioning\app_log.txt"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import build_ui, processor, model

if model is None:
    with open(log_file, "w") as f:
        f.write("ERROR: Model not found\n")
    sys.exit(1)

ui = build_ui()
# launch with no theme param since Gradio 6 moved it
ui.launch(share=False, server_name="127.0.0.1", server_port=7862)
