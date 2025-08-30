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

from sklearn.metrics import confusion_matrix
# from sklearn.tree import plot_tree
# import matplotlib.pyplot as plt
# from sklearn.tree import plot_tree
# from sklearn.tree import export_graphviz
# import graphviz

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from transformer_lens.utils import to_numpy, get_act_name

# %%
# device = "cuda:1" if t.cuda.is_available() else "cpu"
device = "cpu"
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
# end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
options = ["A", "B", "C", "D"]

# %%
num_samples_max = 6000
all_probes_data = {}
for i in trange(num_samples_max):
    # i = 0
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
    # end_thinking_pos = (all_tokens == end_thinking_token_id).nonzero(as_tuple=True)[0]

    # probe
    # with open(BASE_PATH / "act_proj_probe_sentence-6000-5" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
    #     sentense_act = pickle.load(f)
    # act_proj_probe = sentense_act['act_proj_probe'].cpu()
    # act_proj_probe_sm = t.softmax(act_proj_probe, dim=-1)

    # random probe
    # with open(BASE_PATH / "act_proj_random_probe_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
    #     sentense_act_random = pickle.load(f)
    # act_proj_random = sentense_act_random['act_proj_probe'].cpu()
    # act_proj_random_sm = t.softmax(act_proj_random, dim=-1)

    # force answer
    with open(BASE_PATH / "force_answer_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        force_answer_act = pickle.load(f)
    force_ans_logits = force_answer_act['logits_interested'].to(device="cpu", dtype=t.float32)
    force_ans_logits_sm = t.softmax(force_ans_logits, dim=-1)

    force_ans_logits_sm_max_indices = torch.argmax(force_ans_logits_sm, dim=1)

    final_val = force_ans_logits_sm_max_indices[-1].item()

    # Find the first index where it reaches final_val and never changes afterwards
    for i_index in range(len(force_ans_logits_sm_max_indices)):
        if (force_ans_logits_sm_max_indices[i_index:] == final_val).all():
            first_stable_idx = i_index
            break
    
    with open(BASE_PATH / "train_probe_index" / f"mmlu_train_data_batch_{i}.pkl", "wb") as f:
        pickle.dump({
            "question_id": i,
            "sentence_index": first_stable_idx,
            "token_index": end_sentense_pos[first_stable_idx].item(),
        }, f)

# %%
