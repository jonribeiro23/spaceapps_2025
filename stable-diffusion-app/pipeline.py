
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline

def create_pipeline(pipe):
    """
    Creates a LangChain pipeline for text-to-image generation.

    Args:
        pipe (diffusers.StableDiffusionPipeline): The loaded Stable Diffusion pipeline.

    Returns:
        langchain.chains.LLMChain: The LangChain pipeline.
    """
    prompt = PromptTemplate(template="{prompt}", input_variables=["prompt"])
    hf_pipeline = HuggingFacePipeline(pipeline=pipe)
    return LLMChain(prompt=prompt, llm=hf_pipeline)
