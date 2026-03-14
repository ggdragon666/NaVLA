import os
AVAILABLE_MODELS = {
    "llava_llama": "LlavaLlamaForCausalLM, LlavaConfig",
    "navla": "NaVLAForCausalLM, NaVLAConfig",
    "navla_qwen": "NaVLAQwenForCausalLM, NaVLAQwenConfig",
    "navla_gemma": "NaVLAGemmaForCausalLM, NaVLAGemmaConfig",
    # Add other models as needed
}

for model_name, model_classes in AVAILABLE_MODELS.items():
    try:
        exec(f"from .language_model.{model_name} import {model_classes}")
    except Exception as e:
        print(f"Failed to import {model_name} from llava.language_model.{model_name}. Error: {e}")
