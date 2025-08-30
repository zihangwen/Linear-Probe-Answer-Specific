# %%
import pickle
# from collections import defaultdict
import torch as t
# import numpy as np
# import einops
from tqdm import tqdm, trange
import pickle

# from dataclasses import dataclass
from datasets import load_dataset
# from huggingface_hub import hf_hub_download
import torch
# from nnsight import NNsight
# from nnsight import LanguageModel, CONFIG

# from transformer_lens import HookedTransformer
# from transformer_lens import utils as tl_utils

from transformers import AutoModelForCausalLM, AutoTokenizer

# from rich import print as rprint
# from rich.table import Column, Table
# from rich.console import Console
# from rich.terminal_theme import MONOKAI

# from sklearn.tree import plot_tree
# import matplotlib.pyplot as plt
# from sklearn.tree import plot_tree
# from sklearn.tree import export_graphviz
# import graphviz

# from transformer_lens.utils import to_numpy, get_act_name

device = "cuda:2" if torch.cuda.is_available() else "cpu"
t.set_grad_enabled(False)

print(f"Using device: {device}")

# %%
model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
# %%
ds = load_dataset("cais/mmlu", "all")
ds_train = ds["test"]

# %% New prompt template with choice text (restricting to A-E letters)
choice_list = ["A", "B", "C", "D"]
prompt_template = '''Question: {question}
{choice_text}
Think step by step but be brief. Answer with the letter of the correct choice.
Assistant:'''

prompts = [
    prompt_template.format(
        question=data["question"],
        choice_text="\n".join(
            f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
        )
    ) for data in ds_train
]

# print(prompt_template.format(
#     question="<question>",
#     choice_text="\n".join(f"{choice_list[i]}. <choice {i}>" for i in range(4))
#     )
# )
# %%
local_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map=device,
    torch_dtype=torch.float16
)
local_tokenizer = AutoTokenizer.from_pretrained(model_name)

local_model.eval()

# %%
max_tokens = 4096
temperature = 0.6
top_p = 0.95

generation_config = {
    "max_new_tokens": max_tokens,
    "temperature": temperature,
    "top_p": top_p,
    "do_sample": temperature > 0,
    "use_cache": True,
    "pad_token_id": local_tokenizer.eos_token_id
}

# %%
# results = []
# prompts = prompts[:16]
batch_size = 8
# Process prompts in batches
for i in trange(0, len(prompts), batch_size):
    torch.cuda.empty_cache()
    batch_prompts = prompts[i:i+batch_size]
    # print(f"Processing batch {i//batch_size + 1}/{(len(prompts) + batch_size - 1)//batch_size}")
    
    # Tokenize all prompts in the batch
    batch_inputs = local_tokenizer(batch_prompts, padding=True, return_tensors="pt")
    
    # Move inputs to GPU if available
    if torch.cuda.is_available():
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            
    # Generate
    with torch.no_grad():
        batch_outputs = local_model.generate(**batch_inputs, **generation_config)
    
    # Process each output in the batch
    for j, (input_ids, output_ids) in enumerate(zip(batch_inputs["input_ids"], batch_outputs)):
        # Find where the generated text starts (after the prompt)
        input_length = len(input_ids)
        
        # Decode the generated text
        generated_text = local_tokenizer.decode(output_ids[input_length:], skip_special_tokens=True)
        
        q_id = i + j

        if output_ids[-1] == local_tokenizer.eos_token_id:
            finish_reason = "finish"
        else:
            finish_reason = "length"

        result = {
            "question_id": q_id,
            "question": ds_train[q_id],
            "text": generated_text,
            "finish_reason": finish_reason,  # Simplified
            "usage": {"total_tokens": len(output_ids)}
        }
        # results.append(result)

        with open(f"cot_test_data/mmlu_results_batch_{q_id}.pkl", "wb") as f:
            pickle.dump(result, f)

# %%
