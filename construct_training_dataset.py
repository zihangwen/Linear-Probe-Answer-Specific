# %%
import pickle
from pathlib import Path
from collections import defaultdict
# import torch as t
import numpy as np
import einops
# import eindex
from typing import Callable, Optional, Union
import pickle
from time import sleep
from tqdm import tqdm, trange

from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

from dataclasses import dataclass
from datasets import load_dataset
# from huggingface_hub import hf_hub_download
import torch
import wandb

# from nnsight import NNsight
from nnsight import LanguageModel, CONFIG

# from transformer_lens import HookedTransformer
# from transformer_lens import utils as tl_utils

# from transformers import AutoModelForCausalLM, AutoTokenizer

from rich import print as rprint
from rich.table import Column, Table
from rich.console import Console
from rich.terminal_theme import MONOKAI

# from sklearn.tree import plot_tree
# import matplotlib.pyplot as plt
# from sklearn.tree import plot_tree
# from sklearn.tree import export_graphviz
# import graphviz

from transformer_lens.utils import to_numpy, get_act_name

# %%
# device = "cuda:0" if torch.cuda.is_available() else "cpu"
device = "cpu"
print(f"Using device: {device}")
torch.set_grad_enabled(True)


BASE_PATH = Path("/maiziezhou_lab/zihang/mechinterp/Neel9/")
choice_list = ["A", "B", "C", "D"]
choice_to_idx = {choice: idx for idx, choice in enumerate(choice_list)}

prompt_template = '''Question: {question}
{choice_text}
Think step by step but be brief. Answer with the letter of the correct choice.
Assistant:'''

# %%
def construct_dataset(
    model,
    num_samples_max,
    end_thinking_token_id,
    layer,
    save_path: Optional[Path] = None,
    tag: Optional[str] = None,
):
    data_dict = defaultdict(dict)

    if (save_path is not None) and any(save_path.iterdir()):
        print(f"Loading existing data entries from {save_path}.")
        for i_file in save_path.iterdir():
            with open(i_file, "rb") as f:
                data_entry = pickle.load(f)
            if data_entry["llm_answer"] != data_entry["correct_answer"]:
                continue
            data_dict[data_entry["question_id"]] = data_entry
        return data_dict
    
    data_dir = BASE_PATH / "cot_test_data/"
    activation_dir = BASE_PATH / "cot_test_activations/" / f"layer{layer}"
    answer_dir = BASE_PATH / "cot_test_anthropic_answer_Sonnet/"

    for i in trange(num_samples_max):
        with open(data_dir / f"mmlu_results_batch_{i}.pkl", "rb") as f:
            result = pickle.load(f)

        if result['finish_reason'] != 'finish':
            # print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
            continue

        if "</think>" not in result['text']:
            # print(f"Warning: Batch {i} missing </think> token.")
            continue

        with open(activation_dir / f"mmlu_activations_batch_{i}.pkl", "rb") as f:
            activations = pickle.load(f)

        with open(answer_dir / f"mmlu_llm_answer_batch_{i}.pkl", "rb") as f:
            answer = pickle.load(f)
        
        if answer == "UNKNOWN":
            # print(f"Warning: Batch {i} has UNKNOWN answer.")
            continue
        
        data = result['question']
        query = prompt_template.format(
            question=data["question"],
            choice_text="\n".join(
                f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
            )
        )
        all_text = query + result['text']
        inputs = model.tokenizer(all_text, padding=True, return_tensors="pt")['input_ids']

        # ----- ----- after thinking tokens ----- ----- #
        end_thinking_pos = (inputs == end_thinking_token_id).nonzero(as_tuple=True)[1][0]
        data_entry = {
            "question_id": i if tag is None else f"{tag}_{i}",
            "all_tokens": inputs[0][(end_thinking_pos + 1):],
            "activation": activations[0][(end_thinking_pos + 1):],
            "llm_answer": choice_to_idx[answer],
            "correct_answer": result['question']['answer'],
        }

        # ----- ----- all tokens ----- ----- #
        # data_entry = {
        #     "question_id": i,
        #     "all_tokens": inputs[0],
        #     "activation": activations[0],
        #     "llm_answer": choice_to_idx[answer],
        #     "correct_answer": result['question']['answer'],
        # }

        # ----- ----- index tokens ----- ----- #
        # with open(BASE_PATH / "train_probe_index" / f"mmlu_train_data_batch_{i}.pkl", "rb") as f:
        #     index_data = pickle.load(f)
        # first_stable_idx = index_data['token_index']
        # data_entry = {
        #     "question_id": i,
        #     "all_tokens": inputs[0][(first_stable_idx + 1):],
        #     "activation": activations[0][(first_stable_idx + 1):],
        #     "llm_answer": choice_to_idx[answer],
        #     "correct_answer": result['question']['answer'],
        # }

        # ----- ----- index tokens to thinking tokens ----- ----- #
        # with open(BASE_PATH / "train_probe_index" / f"mmlu_train_data_batch_{i}.pkl", "rb") as f:
        #     index_data = pickle.load(f)
        # first_stable_idx = index_data['token_index']
        # end_thinking_pos = (inputs == end_thinking_token_id).nonzero(as_tuple=True)[1][0]
        # data_entry = {
        #     "question_id": i,
        #     "all_tokens": inputs[0][(first_stable_idx + 1):(end_thinking_pos+1)],
        #     "activation": activations[0][(first_stable_idx + 1):(end_thinking_pos+1)],
        #     "llm_answer": choice_to_idx[answer],
        #     "correct_answer": result['question']['answer'],
        # }

        if data_entry["llm_answer"] != data_entry["correct_answer"]:
            # print(f"Warning: Batch {i} answer mismatch: LLM answer {data_entry['llm_answer']} vs correct answer {data_entry['correct_answer']}")
            continue
        
        data_dict[data_entry["question_id"]] = data_entry

        if save_path is not None:
            out_file_name = save_path / f"train_data_{i}.pkl"
            out_file_name.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file_name, "wb") as f:
                pickle.dump(data_entry, f)
    
    return data_dict

# %%
if __name__ == "__main__":
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    model = LanguageModel(model_name, device_map="cpu", dispatch=True)

    end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
    # token_before_thinking = -1
    layer = 31

    # num_samples_max = 3000
    # save_path = BASE_PATH / "train_probe_test_data"
    # data_dict_test = construct_dataset(
    #     model,
    #     num_samples_max,
    #     end_thinking_token_id,
    #     layer,
    #     save_path,
    #     tag="test",
    # )

    num_samples_max = 6000
    save_path = BASE_PATH / "train_probe_data"
    data_dict = construct_dataset(
        model,
        num_samples_max,
        end_thinking_token_id,
        layer,
        save_path,
    )

    all_answers = []
    for key in sorted(data_dict.keys()):
        one_answer = data_dict[key]["llm_answer"]
        all_answers += [one_answer] * data_dict[key]["activation"].shape[0]
    all_answers = torch.tensor(all_answers)

    table = Table("Choice", "Count", "fraction", title=f"Training Data Distribution\n(Total Number: {len(all_answers)})", show_header=True)
    table.add_row("A", str((all_answers == 0).sum().item()), f"{(all_answers == 0).sum()/len(all_answers):.2%}")
    table.add_row("B", str((all_answers == 1).sum().item()), f"{(all_answers == 1).sum()/len(all_answers):.2%}")
    table.add_row("C", str((all_answers == 2).sum().item()), f"{(all_answers == 2).sum()/len(all_answers):.2%}")
    table.add_row("D", str((all_answers == 3).sum().item()), f"{(all_answers == 3).sum()/len(all_answers):.2%}")
    # table.add_row("UNKNOWN",
    console = Console(record=True)
    console.print(table)
    console.save_svg(f"figures/table_train_choice_dist.svg", theme=MONOKAI)


# %%
