import logging
import os
import tempfile
import threading
import time

import gradio as gr
import numpy as np
import rembg
import torch
from PIL import Image
from functools import partial

from tsr.system import TSR
from mesh_inspector import inspect_to_directory
from text_job import run_text_job
import trimesh
from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation

import argparse
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent

if torch.cuda.is_available():
    device = "cuda:0"
else:
    device = "cpu"

# Lazy-load TripoSR only when image generation is requested. Serialize
# both generation modes so they cannot compete for GPU memory.
model = None
generation_lock = threading.Lock()


def get_image_model():
    global model
    if model is None:
        model = TSR.from_pretrained(
            "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
        )
        model.renderer.set_chunk_size(8192)
    return model


rembg_session = rembg.new_session(
    providers=["CPUExecutionProvider"]
)


def check_input_image(input_image):
    if input_image is None:
        raise gr.Error("No image uploaded!")


def preprocess(input_image, do_remove_background, foreground_ratio):
    def fill_background(image):
        image = np.array(image).astype(np.float32) / 255.0
        image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
        image = Image.fromarray((image * 255.0).astype(np.uint8))
        return image

    if do_remove_background:
        image = input_image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        image = input_image
        if image.mode == "RGBA":
            image = fill_background(image)
    return image


def generate(image, mc_resolution, formats=("obj", "glb")):
    with generation_lock:
        active_model = get_image_model()
        try:
            active_model.to(device)
            with torch.no_grad():
                scene_codes = active_model(image, device=device)
                mesh = active_model.extract_mesh(scene_codes, True, resolution=int(mc_resolution))[0]
            del scene_codes
            mesh = to_gradio_3d_orientation(mesh)
            folder = Path(tempfile.mkdtemp(prefix="triposr-"))
            rv = []
            for fmt in formats:
                mesh_path = folder / f"mesh.{fmt}"
                mesh.export(str(mesh_path))
                rv.append(str(mesh_path))
            return rv
        finally:
            # Keep the loaded model on CPU between jobs, freeing GPU for Shap-E.
            active_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def generate_text(prompt, seed, steps, guidance, text_device):
    try:
        with generation_lock:
            folder, summary = run_text_job(prompt, int(seed), int(steps), float(guidance), text_device)
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc))
    return (str(folder / "mesh.glb"), str(folder / "mesh_diagnostics.glb"), summary,
            str(folder / "mesh.obj"), str(folder / "mesh_quality.json"),
            str(folder / "mesh_diagnostics.ply"), str(folder / "generation.json"))


def inspect_generated(mesh_path):
    if not mesh_path:
        raise gr.Error('Generate a mesh first')
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    folder = tempfile.mkdtemp(prefix='mesh-inspection-')
    report = inspect_to_directory(mesh, folder)
    return {k: v for k, v in report.items() if k != 'regions'}, os.path.join(folder, 'mesh_quality.json'), os.path.join(folder, 'mesh_diagnostics.ply')


def run_example(image_pil):
    preprocessed = preprocess(image_pil, False, 0.9)
    mesh_name_obj, mesh_name_glb = generate(preprocessed, 256, ["obj", "glb"])
    return preprocessed, mesh_name_obj, mesh_name_glb


with gr.Blocks(title="Project 3 | 3D Generation") as interface:
    gr.Markdown(
        """
    # TripoSR Demo
    [TripoSR](https://github.com/VAST-AI-Research/TripoSR) is a state-of-the-art open-source model for **fast** feedforward 3D reconstruction from a single image, collaboratively developed by [Tripo AI](https://www.tripo3d.ai/) and [Stability AI](https://stability.ai/).
    
    **Tips:**
    1. If you find the result is unsatisfied, please try to change the foreground ratio. It might improve the results.
    2. It's better to disable "Remove Background" for the provided examples (except fot the last one) since they have been already preprocessed.
    3. Otherwise, please disable "Remove Background" option only if your input image is RGBA with transparent background, image contents are centered and occupy more than 70% of image width or height.
    """
    )
    with gr.Row(variant="panel"):
        with gr.Column():
            with gr.Row():
                input_image = gr.Image(
                    label="Input Image",
                    image_mode="RGBA",
                    sources="upload",
                    type="pil",
                    elem_id="content_image",
                )
                processed_image = gr.Image(label="Processed Image", interactive=False)
            with gr.Row():
                with gr.Group():
                    do_remove_background = gr.Checkbox(
                        label="Remove Background", value=True
                    )
                    foreground_ratio = gr.Slider(
                        label="Foreground Ratio",
                        minimum=0.5,
                        maximum=1.0,
                        value=0.85,
                        step=0.05,
                    )
                    mc_resolution = gr.Slider(
                        label="Marching Cubes Resolution",
                        minimum=32,
                        maximum=320,
                        value=256,
                        step=32
                    )
            with gr.Row():
                submit = gr.Button("Generate", elem_id="generate", variant="primary")
        with gr.Column():
            with gr.Tab("OBJ"):
                output_model_obj = gr.Model3D(
                    label="Output Model (OBJ Format)",
                    interactive=False,
                )
                gr.Markdown("Note: The model shown here is flipped. Download to get correct results.")
            with gr.Tab("GLB"):
                output_model_glb = gr.Model3D(
                    label="Output Model (GLB Format)",
                    interactive=False,
                )
                gr.Markdown("Note: The model shown here has a darker appearance. Download to get correct results.")
    with gr.Row():
        inspect_button = gr.Button('Inspect generated mesh')
        quality_report = gr.JSON(label='Mesh topology report')
        report_file = gr.File(label='Full report (JSON)')
        diagnostics_file = gr.File(label='Diagnostic PLY (open in MeshLab)')
    inspect_button.click(fn=inspect_generated, inputs=[output_model_obj], outputs=[quality_report, report_file, diagnostics_file])
    with gr.Row(variant="panel"):
        gr.Examples(
            examples=[
                str(PROJECT_DIR / "examples" / "hamburger.png"),
                str(PROJECT_DIR / "examples" / "poly_fox.png"),
                str(PROJECT_DIR / "examples" / "robot.png"),
                str(PROJECT_DIR / "examples" / "teapot.png"),
                str(PROJECT_DIR / "examples" / "tiger_girl.png"),
                str(PROJECT_DIR / "examples" / "horse.png"),
                str(PROJECT_DIR / "examples" / "flamingo.png"),
                str(PROJECT_DIR / "examples" / "unicorn.png"),
                str(PROJECT_DIR / "examples" / "chair.png"),
                str(PROJECT_DIR / "examples" / "iso_house.png"),
                str(PROJECT_DIR / "examples" / "marble.png"),
                str(PROJECT_DIR / "examples" / "police_woman.png"),
                str(PROJECT_DIR / "examples" / "captured.jpeg"),
            ],
            inputs=[input_image],
            outputs=[processed_image, output_model_obj, output_model_glb],
            cache_examples=False,
            fn=partial(run_example),
            label="Examples",
            examples_per_page=20,
        )
    with gr.Accordion("Text-to-3D (Shap-E)", open=True):
        gr.Markdown("Generate from an English prompt in the isolated Shap-E environment. Mesh inspection runs automatically.")
        with gr.Row():
            with gr.Column():
                text_prompt = gr.Textbox(label="Text prompt", value="A brown horse", lines=2)
                text_seed = gr.Slider(0, 4294967295, step=1, value=42, label="Seed")
                text_steps = gr.Slider(8, 128, step=8, value=32, label="Diffusion steps")
                text_guidance = gr.Slider(1, 30, step=0.5, value=15, label="Guidance scale")
                text_device = gr.Dropdown(["auto", "cuda", "cpu"], value="auto", label="Shap-E device")
                text_submit = gr.Button("Generate and inspect from prompt", variant="primary")
            with gr.Column():
                text_mesh = gr.Model3D(label="Generated mesh (GLB)", interactive=False)
                text_diagnostics = gr.Model3D(label="Topology diagnostics (red: boundary, orange: non-manifold)", interactive=False)
        text_report = gr.JSON(label="Text-to-3D quality report")
        with gr.Row():
            text_obj = gr.File(label="Original OBJ")
            text_json = gr.File(label="Mesh quality JSON")
            text_ply = gr.File(label="Diagnostic PLY")
            text_metadata = gr.File(label="Generation metadata")
        text_submit.click(fn=generate_text,
                          inputs=[text_prompt, text_seed, text_steps, text_guidance, text_device],
                          outputs=[text_mesh, text_diagnostics, text_report, text_obj,
                                   text_json, text_ply, text_metadata])

    submit.click(fn=check_input_image, inputs=[input_image]).success(
        fn=preprocess,
        inputs=[input_image, do_remove_background, foreground_ratio],
        outputs=[processed_image],
    ).success(
        fn=generate,
        inputs=[processed_image, mc_resolution],
        outputs=[output_model_obj, output_model_glb],
    )



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--username', type=str, default=None, help='Username for authentication')
    parser.add_argument('--password', type=str, default=None, help='Password for authentication')
    parser.add_argument('--port', type=int, default=7860, help='Port to run the server listener on')
    parser.add_argument("--listen", action='store_true', help="launch gradio with 0.0.0.0 as server name, allowing to respond to network requests")
    parser.add_argument("--share", action='store_true', help="use share=True for gradio and make the UI accessible through their site")
    parser.add_argument("--queuesize", type=int, default=1, help="launch gradio queue max_size")
    args = parser.parse_args()
    interface.queue(max_size=args.queuesize)
    interface.launch(
        auth=(args.username, args.password) if (args.username and args.password) else None,
        share=args.share,
        server_name="0.0.0.0" if args.listen else None, 
        server_port=args.port
    )

