I have created the application. To run it, please follow these steps:

1.  **Install dependencies:**
    Open a terminal in the `stable-diffusion-app` directory and run:
    ```
    pip install -r requirements.txt
    ```

2.  **Run the application:**
    ```
    python app.py
    ```

This will launch a Gradio web interface. You can then open your browser and go to the URL provided in the terminal (usually http://127.0.0.1:7860).

**About the model and memory optimizations:**

*   **Model:** The application uses the `runwayml/stable-diffusion-v1-5` model with `fp32` precision. This was changed from `fp16` to prevent numerical instability issues.
*   **Attention Slicing:** This technique is enabled by default to reduce VRAM usage during image generation. It splits the attention computation into smaller chunks, which uses less memory at the cost of a small performance hit.
*   **Model Offloading (Optional):** If you still encounter out-of-memory errors, you can enable sequential CPU offloading by uncommenting the line `pipe.enable_sequential_cpu_offload()` in `model_loader.py`. This will move parts of the model to your system's RAM, which will significantly reduce VRAM usage but will also be slower.

Enjoy generating images!