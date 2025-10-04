
import gradio as gr
import torch
from model_loader import load_model
from pipeline import create_pipeline

def generate_image(prompt, num_steps, guidance_scale, height, width):
    """
    Generates an image from a text prompt using the Stable Diffusion model.

    Args:
        prompt (str): The text prompt.
        num_steps (int): The number of inference steps.
        guidance_scale (float): The guidance scale.
        height (int): The height of the image.
        width (int): The width of the image.

    Returns:
        PIL.Image.Image: The generated image.
    """
    try:
        pipe = load_model()
        if pipe is None:
            return None, "Error loading model. Please check the logs."


        image = pipe(
            prompt,
            num_inference_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            height=int(height),
            width=int(width),
        ).images[0]
        return image, None
    except torch.cuda.OutOfMemoryError:
        return None, "Out of GPU memory. Try reducing the image size or number of steps."
    except Exception as e:
        return None, f"An error occurred: {e}"

iface = gr.Interface(
    fn=generate_image,
    inputs=[
        gr.Textbox(label="Prompt"),
        gr.Slider(minimum=1, maximum=100, value=50, label="Inference Steps"),
        gr.Slider(minimum=1, maximum=20, value=7.5, label="Guidance Scale"),
        gr.Slider(minimum=256, maximum=1024, step=64, value=512, label="Height"),
        gr.Slider(minimum=256, maximum=1024, step=64, value=512, label="Width"),
    ],
    outputs=[
        gr.Image(label="Generated Image"),
        gr.Textbox(label="Error")
    ],
    title="Stable Diffusion on a 4GB GPU",
    description="Generate images from text prompts using a memory-efficient Stable Diffusion pipeline."
)

if __name__ == "__main__":
    iface.launch()
