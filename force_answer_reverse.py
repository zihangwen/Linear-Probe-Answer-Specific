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
# model = LanguageModel(model_name, device_map=device, dispatch=True)
model = LanguageModel(model_name, device_map=device, torch_dtype=t.bfloat16)

token_id_interested = model.tokenizer.convert_tokens_to_ids(choice_list)
end_sentense_token_id = model.tokenizer.convert_tokens_to_ids(".")

# %%
# i = 0
# num_samples_max = 6000
t_list = [_ for _ in range(3000)]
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

    logits_interested_list = []

    mini_batch_size = 16
    # Process in mini-batches
    for i_mini_batch in range(0, len(force_answer_text_list), mini_batch_size):
        batch_prompts = force_answer_text_list[i_mini_batch : i_mini_batch + mini_batch_size]

        t.cuda.empty_cache()
        with model.trace(remote=False) as tracer:
            with tracer.invoke(batch_prompts) as invoker:
                # shape: [batch_size, vocab_size] after slicing
                output = model.output.logits[:, -1, token_id_interested].save()

        logits_interested_list.append(output.cpu())

    # Concatenate all batches into one tensor
    logits_interested_list = t.cat(logits_interested_list, dim=0)


    # with model.trace(remote=True) as tracer:
    #     with tracer.invoke(force_answer_text_list) as invoker:
    #         output = model.output.logits[:, -1, token_id_interested].save()
    
    # logits_interested = output.cpu()

    # data_entry = {
    #     "question_id": i,
    #     "llm_answer": choice_to_idx[answer],
    #     "correct_answer": result['question']['answer'],
    #     "logits_interested": logits_interested,
    # }

    # logits_interested_list = []
    # for pos in end_sentense_pos:
    #     torch.cuda.empty_cache()
    #     force_answer_text = model.tokenizer.decode(all_tokens[:(pos+1)], skip_special_tokens=True) + force_answer_template
    #     with model.trace(remote=False) as tracer:
    #         with tracer.invoke(force_answer_text) as invoker:
    #             output = model.output.logits[:, -1, token_id_interested].save()
        
    #     logits_interested = output.cpu()
    #     logits_interested_list.append(logits_interested)

    # logits_interested_list = t.cat(logits_interested_list, dim=0)

    data_entry = {
        "question_id": i,
        "llm_answer": choice_to_idx[answer],
        "correct_answer": result['question']['answer'],
        "logits_interested": logits_interested_list,
    }

    with open(BASE_PATH / "force_answer_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "wb") as f:
        pickle.dump(data_entry, f)

# %%
