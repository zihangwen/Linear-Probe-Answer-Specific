# %%
import pickle
from collections import defaultdict
import torch as t
import numpy as np
import einops
from tqdm import tqdm, trange

from dataclasses import dataclass
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import torch
from nnsight import NNsight
from nnsight import LanguageModel, CONFIG

from transformer_lens import HookedTransformer
from transformer_lens import utils as tl_utils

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

from transformer_lens.utils import to_numpy, get_act_name

device = "cuda:0" if t.cuda.is_available() else "cpu"
# t.set_grad_enabled(False)

print(f"Using device: {device}")
t.set_grad_enabled(False)
# device = "cpu"

# %%
model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

model = LanguageModel(model_name, device_map=device, dispatch=True)

# local_tokenizer = AutoTokenizer.from_pretrained(model_name)
# CONFIG.set_default_api_key("9e17c92751024c748f02603024082302")
# prompt= "The Eiffel Tower is in the city of"
# with model.trace(remote=False) as tracer:
#     with tracer.invoke(prompt) as invoker:
#         output = model.output.save()

# %%
ds = load_dataset("cais/mmlu", "all")
ds_train = ds["auxiliary_train"]

# %%
# letter_keys = [data["answerKey"] in ["A", "B", "C", "D", "E"] for data in ds_train]
# non_letter_keys = np.where(np.array(letter_keys) == False)[0]
# print(f"Number of non-letter answer keys: {len(non_letter_keys)}")
# print(f"Indices of non-letter answer keys: {non_letter_keys}")

# %% New prompt template with choice text (restricting to A-E letters)
choice_list = ["A", "B", "C", "D"]
prompt_template = '''Question: {question}
{choice_text}
Think step by step but be brief. Answer with the letter of the correct choice.
Assistant:'''

# prompts = [
#     prompt_template.format(
#         question=data["question"],
#         choice_text="\n".join(
#             f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
#         )
#     ) for data in ds_train
# ]

# %%
# prompt = prompts[0]
# with model.trace(remote=False) as tracer:
#     with tracer.invoke(prompt) as invoker:
#         output = model.output.save()

# %%
layer = 31
for i in trange(3000):
    # i = 0
    torch.cuda.empty_cache()
    with open(f"cot_test_data/mmlu_results_batch_{i}.pkl", "rb") as f:
        result = pickle.load(f)

    if result['finish_reason'] != 'finish':
        # print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
        continue

    if "</think>" not in result['text']:
        # print(f"Warning: Batch {i} missing </think> token.")
        continue

    data = result['question']
    query = prompt_template.format(
        question=data["question"],
        choice_text="\n".join(
            f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
        )
    )
    all_text = query + result['text']
    inputs = model.tokenizer(all_text, padding=True, return_tensors="pt")

    with model.trace(remote=False) as tracer:
        with tracer.invoke(all_text) as invoker:
            output = model.model.layers[layer].output.save()
    
    with open(f"cot_test_activations/layer{layer}/mmlu_activations_batch_{i}.pkl", "wb") as f:
        pickle.dump(output.to("cpu"), f)

# %%