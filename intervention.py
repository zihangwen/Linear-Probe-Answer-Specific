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
index_list = [0, 1, 2, 3]

prompt_template = '''Question: {question}
{choice_text}
Think step by step but be brief. Answer with the letter of the correct choice.
Assistant:'''

force_answer_template = "\nTherefore, the final answer is \\box{"

# %%
model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
# model = LanguageModel(model_name, device_map=device, dispatch=True)
model = LanguageModel(model_name, device_map=device, torch_dtype=t.bfloat16)

token_id_interested = model.tokenizer.convert_tokens_to_ids(choice_list)
end_sentense_token_id = model.tokenizer.convert_tokens_to_ids(".")
end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
options = ["A", "B", "C", "D"]

# %% loading probe
probe_path = BASE_PATH / "probes" / "linear_probe_layer31_trial-6000-6.pt"
probes = torch.load(probe_path).to(device).detach()

probes_dict = {
    "0-1": (probes[:, 0] - probes[:, 1]).to(device),
    "0-2": (probes[:, 0] - probes[:, 2]).to(device),
    "0-3": (probes[:, 0] - probes[:, 3]).to(device),
    "1-0": (probes[:, 1] - probes[:, 0]).to(device),
    "1-2": (probes[:, 1] - probes[:, 2]).to(device),
    "1-3": (probes[:, 1] - probes[:, 3]).to(device),
    "2-0": (probes[:, 2] - probes[:, 0]).to(device),
    "2-1": (probes[:, 2] - probes[:, 1]).to(device),
    "2-3": (probes[:, 2] - probes[:, 3]).to(device),
    "3-0": (probes[:, 3] - probes[:, 0]).to(device),
    "3-1": (probes[:, 3] - probes[:, 1]).to(device),
    "3-2": (probes[:, 3] - probes[:, 2]).to(device),
}
alpha = 2.0
# probe_path = BASE_PATH / "probes" / "linear_probe_layer31_random.pt"
# random_probes = torch.load(probe_path).to(device).detach()
for key in probes_dict:
    # print(t.norm(probes_dict[key]))
    probes_dict[key] = probes_dict[key] / t.norm(probes_dict[key])

# %%
# layer = 31
# for i in trange(3000):
#     # i = 0
#     torch.cuda.empty_cache()
#     with open(f"cot_test_data/mmlu_results_batch_{i}.pkl", "rb") as f:
#         result = pickle.load(f)

#     if result['finish_reason'] != 'finish':
#         # print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
#         continue

#     if "</think>" not in result['text']:
#         # print(f"Warning: Batch {i} missing </think> token.")
#         continue

#     data = result['question']
#     query = prompt_template.format(
#         question=data["question"],
#         choice_text="\n".join(
#             f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
#         )
#     )
#     all_text = query + result['text']
#     inputs = model.tokenizer(all_text, padding=True, return_tensors="pt")

#     with model.trace(remote=False) as tracer:
#         with tracer.invoke(all_text) as invoker:
#             output = model.model.layers[layer].output.save()
    
# %%
# t_list = [_ for _ in range(30,6000)]
t_list = [_ for _ in range(0,10)] + [1401, 1643, 2300, 3015, 3236, 4716, 4809]
for i in tqdm(t_list):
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

    # with open(activation_dir / f"mmlu_activations_batch_{i}.pkl", "rb") as f:
    #     activations = pickle.load(f)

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

    force_answer_text_list = [
        model.tokenizer.decode(all_tokens[:(pos+1)], skip_special_tokens=True) + force_answer_template
        for pos in end_sentense_pos
    ]

    llm_answer = choice_to_idx[answer]
    diff = [i_index for i_index in index_list if i_index != llm_answer]
    probe_keys = [f"{i_index}-{llm_answer}" for i_index in diff]

    intervention_dict = defaultdict(list)
    # logits_interested_list = []
    intervention_dict_0 = []
    intervention_dict_1 = []
    intervention_dict_2 = []

    mini_batch_size = 16
    # Process in mini-batches
    for i_mini_batch in range(0, len(force_answer_text_list), mini_batch_size):
        t.cuda.empty_cache()
        batch_prompts = force_answer_text_list[i_mini_batch : i_mini_batch + mini_batch_size]

        i_probe = probes_dict[probe_keys[0]].unsqueeze(0)
        with model.trace(remote=False) as tracer:
            with tracer.invoke(batch_prompts) as invoker:
                # shape: [batch_size, vocab_size] after slicing
                for layer in range(32):
                    model.model.layers[layer].output[:, -1] += alpha * i_probe
                output = model.output.logits[:, -1, token_id_interested].save()
        intervention_dict_0.append(output.cpu())

        i_probe = probes_dict[probe_keys[1]].unsqueeze(0)
        with model.trace(remote=False) as tracer:
            with tracer.invoke(batch_prompts) as invoker:
                # shape: [batch_size, vocab_size] after slicing
                for layer in range(32):
                    model.model.layers[layer].output[:, -1] += alpha * i_probe
                output = model.output.logits[:, -1, token_id_interested].save()
        intervention_dict_1.append(output.cpu())

        i_probe = probes_dict[probe_keys[2]].unsqueeze(0)
        with model.trace(remote=False) as tracer:
            with tracer.invoke(batch_prompts) as invoker:
                # shape: [batch_size, vocab_size] after slicing
                for layer in range(32):
                    model.model.layers[layer].output[:, -1] += alpha * i_probe
                output = model.output.logits[:, -1, token_id_interested].save()
        intervention_dict_2.append(output.cpu())

        # with model.trace(remote=False) as tracer:
        #     with tracer.invoke(batch_prompts) as invoker:
        #         # shape: [batch_size, vocab_size] after slicing
        #         output = model.output.logits[:, -1, token_id_interested].save()
        # logits_interested_list.append(output.cpu())

    # Concatenate all batches into one tensor
    # for i_probe_key in probe_keys:
    #     intervention_dict[i_probe_key] = t.cat(intervention_dict[i_probe_key], dim=0).cpu()
    # logits_interested_list = t.cat(logits_interested_list, dim=0)
    intervention_dict[probe_keys[0]] = t.cat(intervention_dict_0, dim=0)
    intervention_dict[probe_keys[1]] = t.cat(intervention_dict_1, dim=0)
    intervention_dict[probe_keys[2]] = t.cat(intervention_dict_2, dim=0)

    data_entry = {
        "question_id": i,
        "llm_answer": llm_answer,
        "correct_answer": result['question']['answer'],
        "probe_keys": probe_keys,
        "intervention_dict": intervention_dict,
    }

    with open(BASE_PATH / "intervention_results" / f"mmlu_logits_interests_batch_{i}.pkl", "wb") as f:
        pickle.dump(data_entry, f)

# %%