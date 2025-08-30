# %%
import pickle
from collections import defaultdict
import torch as t
import numpy as np
import einops
import pickle
from time import sleep

from dataclasses import dataclass
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import torch
from nnsight import NNsight
from nnsight import LanguageModel, CONFIG

from transformer_lens import HookedTransformer
from transformer_lens import utils as tl_utils

from transformers import AutoModelForCausalLM, AutoTokenizer
# from openai import OpenAI
from anthropic import Anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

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

# device = "cuda:2" if torch.cuda.is_available() else "cpu"
# t.set_grad_enabled(False)

# print(f"Using device: {device}")

# %%
choice_list = ["A", "B", "C", "D"]
query_template = '''Question: {question}
{choice_text}'''

prompt_template = """Given the following query and source, extract the value that answers the query. If a letter answer is found, provide only the letter answer with no additional text or formatting. If no clear value can be found, respond with "UNKNOWN".

Query: `{query}`

source: `{source}`

So the letter answer is: """

# %%
client = Anthropic(api_key="KEY")

# %%
# model_id = "claude-sonnet-4-20250514"  # example

# for i in range(4096):
# i=0
# with open(f"cot_data/mmlu_results_batch_{i}.pkl", "rb") as f:
#     result = pickle.load(f)

# # if result['finish_reason'] != 'finish':
# #     print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
# #     continue

# # if "</think>" not in result['text']:
# #     print(f"Warning: Batch {i} missing </think> token.")
# #     continue

# data = result['question']
# query = query_template.format(
#     question=data["question"],
#     choice_text="\n".join(
#         f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
#     )
# )

# prompt = prompt_template.format(
#     query=query,
#     source=result['text'].split("</think>")[-1].strip()
# )

# response = client.messages.create(
#     model=model_id,
#     max_tokens=5,
#     messages=[
#         {"role": "user", "content": prompt}
#     ]
# )

# llm_answer = response.content[0].text.strip()

# with open(f"cot_anthropic_answer_Sonnet/mmlu_llm_answer_batch_{i}.pkl", "wb") as f:
#     pickle.dump(llm_answer, f)

# %%
model_id = "claude-sonnet-4-20250514"  # example
requests = []
for i in range(0, 3000):
    with open(f"cot_test_data/mmlu_results_batch_{i}.pkl", "rb") as f:
        result = pickle.load(f)

    if result['finish_reason'] != 'finish':
        print(f"Warning: Batch {i} did not finish properly with reason {result['finish_reason']}")
        continue

    if "</think>" not in result['text']:
        print(f"Warning: Batch {i} missing </think> token.")
        continue

    data = result['question']
    query = query_template.format(
        question=data["question"],
        choice_text="\n".join(
            f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
        )
    )

    prompt = prompt_template.format(
        query=query,
        source=result['text'].split("</think>")[-1].strip()
    )

    requests.append(
        Request(
            custom_id=f"req-{i}",
            params=MessageCreateParamsNonStreaming(
                model=model_id,  # for example
                max_tokens=5,
                messages=[{"role": "user", "content": prompt}]
            )
        )
    )

message_batch = client.messages.batches.create(requests=requests)
batch_id = message_batch.id
print("Batch created:", batch_id)

# %%
# results_dict = {}
# for result in client.messages.batches.results("msg"):
#     id = result.custom_id
#     i = int(id.split("-")[-1])
#     output = result.result.message.content[0].text.strip()
#     # if output == "B. heating the soup":
#     #     output = "B"
#     # if output == "B and C":
#     #     output = "UNKNOWN"
#     if output not in choice_list:
#         output = "UNKNOWN"
#     results_dict[i] = output

#     # with open(f"cot_test_anthropic_answer_Sonnet/mmlu_llm_answer_batch_{i}.pkl", "wb") as f:
#     #     pickle.dump(output, f)

results_dict = {}
for result in client.messages.batches.results("msg"):
    id = result.custom_id
    i = int(id.split("-")[-1])
    output = result.result.message.content[0].text.strip()
    # if output == "B. heating the soup":
    #     output = "B"
    # if output == "B and C":
    #     output = "UNKNOWN"
    if output not in choice_list:
        output = "UNKNOWN"
    results_dict[i] = output

for result in client.messages.batches.results("msg"):
    id = result.custom_id
    i = int(id.split("-")[-1])
    output = result.result.message.content[0].text.strip()
    # if output == "B. heating the soup":
    #     output = "B"
    # if output == "B and C":
    #     output = "UNKNOWN"
    if output not in choice_list:
        output = "UNKNOWN"
    results_dict[i] = output


# %%
results_list = [value for key, value in sorted(results_dict.items())]
results_list = np.array(results_list)
# (results_list == "UNKNOWN").sum(), (results_list == "A").sum(), (results_list == "B").sum(), (results_list == "C").sum(), (results_list == "D").sum()
# print("Results distribution:")
# print(f"UNKNOWN: {(results_list == 'UNKNOWN').sum()}")
# print(f"A: {(results_list == 'A').sum()}")
# print(f"B: {(results_list == 'B').sum()}")
# print(f"C: {(results_list == 'C').sum()}")
# print(f"D: {(results_list == 'D').sum()}")

# %%
results_list = results_list[results_list != "UNKNOWN"]
table = Table("Choice", "Count", "fraction", title=f"Results Distribution\n(Number of questions: {len(results_list)})", show_header=True)
table.add_row("A", str((results_list == 'A').sum()), f"{(results_list == 'A').sum()/len(results_list):.2%}")
table.add_row("B", str((results_list == 'B').sum()), f"{(results_list == 'B').sum()/len(results_list):.2%}")
table.add_row("C", str((results_list == 'C').sum()), f"{(results_list == 'C').sum()/len(results_list):.2%}")
table.add_row("D", str((results_list == 'D').sum()), f"{(results_list == 'D').sum()/len(results_list):.2%}")
# table.add_row("UNKNOWN", str((results_list == 'UNKNOWN').sum()), f"{(results_list == 'UNKNOWN').sum()/len(results_list):.2%}")

console = Console(record=True)
console.print(table)
console.save_svg(f"figures/table_choice_dist.svg", theme=MONOKAI)

# %%
