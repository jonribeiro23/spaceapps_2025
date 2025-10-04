
import torch
from diffusers import StableDiffusionPipeline

def load_model(model_id="runwayml/stable-diffusion-v1-5"):
    """
    Downloads, caches, and loads the Stable Diffusion model with memory-efficient settings.

    Args:
        model_id (str): The ID of the model to load from Hugging Face.

    Returns:
        diffusers.StableDiffusionPipeline: The loaded Stable Diffusion pipeline.
    """
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            safety_checker=None
        )
        pipe.to("cuda")
        pipe.enable_attention_slicing()
        # pipe.enable_sequential_cpu_offload() # Enable if still running out of memory
        return pipe
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
