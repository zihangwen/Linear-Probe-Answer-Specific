# %%
import pickle
from collections import defaultdict
import torch as t
import numpy as np
import einops
from tqdm import tqdm, trange
from pathlib import Path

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

# %%
device = "cuda:0" if t.cuda.is_available() else "cpu"
# device = "cpu"
print(f"Using device: {device}")
t.set_grad_enabled(False)

BASE_PATH = Path("/maiziezhou_lab/zihang/mechinterp/Neel9/")
choice_list = ["A", "B", "C", "D"]
choice_to_idx = {choice: idx for idx, choice in enumerate(choice_list)}

prompt_template = '''Question: {question}
{choice_text}
Think step by step but be brief. Answer with the letter of the correct choice.
Assistant:'''

force_answer_template = "\nTherefore, the final answer is \\box{"

# %%
model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
model = LanguageModel(model_name, device_map=device, dispatch=True)

token_id_interested = model.tokenizer.convert_tokens_to_ids(choice_list)
end_sentense_token_id = model.tokenizer.convert_tokens_to_ids(".")

# %% loading probe
# probe_path = BASE_PATH / "probes" / "linear_probe_layer31_random.pt"
# probes = t.load(probe_path).to(device).detach()

# out_put_path = BASE_PATH / "act_proj_random_probe_sentence"
# out_put_path.mkdir(parents=True, exist_ok=True)

probe_path = BASE_PATH / "probes" / "linear_probe_layer31_trial-6000-6.pt"
probes = t.load(probe_path).to(device).detach()

out_put_path = BASE_PATH / "act_proj_probe_sentence-6000-6"
out_put_path.mkdir(parents=True, exist_ok=True)

# %%
# i = 0
layer = 31
num_samples_max = 6000
for i in trange(num_samples_max):
    with open(BASE_PATH / "cot_data" / f"mmlu_results_batch_{i}.pkl", "rb") as f:
        result = pickle.load(f)

    if result['finish_reason'] != 'finish':
        # print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
        continue
        # raise ValueError(f"Batch {i} did not finish properly with reason {result['finish_reason']}")

    if "</think>" not in result['text']:
        # print(f"Warning: Batch {i} missing </think> token.")
        continue
        # raise ValueError(f"Batch {i} missing </think> token.")

    with open(BASE_PATH / "cot_activations" / f"layer{layer}" / f"mmlu_activations_batch_{i}.pkl", "rb") as f:
        activations = pickle.load(f)

    with open(BASE_PATH / "cot_anthropic_answer_Sonnet" / f"mmlu_llm_answer_batch_{i}.pkl", "rb") as f:
        answer = pickle.load(f)

    if answer == "UNKNOWN":
        # print(f"Warning: Batch {i} has UNKNOWN answer.")
        continue
        # raise ValueError(f"Batch {i} has UNKNOWN answer.")

    data = result['question']
    query = prompt_template.format(
        question=data["question"],
        choice_text="\n".join(
            f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
        )
    )
    all_text = query + result['text']
    all_tokens = model.tokenizer(all_text, padding=True, return_tensors="pt")['input_ids'][0]

    end_sentense_pos = t.where(all_tokens == end_sentense_token_id)[0]

    act_proj_probe = einops.einsum(
        activations[0, end_sentense_pos, :].to(device),
        probes,
        "pos d_model, d_model d_latent -> pos d_latent"
    )

    data_entry = {
        "question_id": i,
        "llm_answer": choice_to_idx[answer],
        "correct_answer": result['question']['answer'],
        "act_proj_probe": act_proj_probe,
    }
    
    with open(out_put_path / f"mmlu_logits_interests_batch_{i}.pkl", "wb") as f:
        pickle.dump(data_entry, f)
        
# %%
