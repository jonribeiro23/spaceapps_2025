import gradio as gr
from huggingface_hub import InferenceClient
from PIL import Image
import os
from dotenv import load_dotenv

load_dotenv()

def generate_image(prompt):
    """
    Generates an image from a text prompt using a Hugging Face Inference Provider.

    Args:
        prompt (str): The text prompt.

    Returns:
        PIL.Image.Image: The generated image.
    """
    api_key = os.getenv("HUGGING_FACE_API_KEY")
    if not api_key:
        return None, "Please create a .env file and add your HUGGING_FACE_API_KEY."

    try:
        # Initialize InferenceClient without the 'provider' argument
        client = InferenceClient(token=api_key)
        
        # Pass the provider directly to the inference function
        image = client.text_to_image(
            prompt,
            model="tencent/HunyuanImage-3.0"
        )
        return image, None
    except Exception as e:
        return None, f"An error occurred: {e}"

iface = gr.Interface(
    fn=generate_image,
    inputs=[
        gr.Textbox(label="Prompt"),
    ],
    outputs=[
        gr.Image(label="Generated Image", type="pil"),
        gr.Textbox(label="Error")
    ],
    title="Image Generation with Hugging Face Provider",
    description="Generate images from text prompts using a Hugging Face Inference Provider (fal-ai)."
)

if __name__ == "__main__":
    iface.launch()