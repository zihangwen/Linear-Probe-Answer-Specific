# %%
import pickle
from collections import defaultdict
import torch as t
import numpy as np
import einops
from tqdm import tqdm, trange
from pathlib import Path
from copy import deepcopy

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
# device = "cuda:1" if torch.cuda.is_available() else "cpu"
device = "cpu"
print(f"Using device: {device}")
torch.set_grad_enabled(False)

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
end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
options = ["A", "B", "C", "D"]

# %% loading probe
probe_path = BASE_PATH / "probes" / "linear_probe_layer31_trial-6000-6.pt"
probes = torch.load(probe_path).to(device).detach()

probe_path = BASE_PATH / "probes" / "linear_probe_layer31_random.pt"
random_probes = torch.load(probe_path).to(device).detach()

# %%
def compute_aligned_diagonals(y_true_list, y_pred_list, orient="left"):
    max_len = max(len(seq) for seq in y_true_list)
    aligned_true = []
    aligned_pred = []

    # Left-align: pad on the right
    if orient == "left":
        for t, p in zip(y_true_list, y_pred_list):
            pad_len = max_len - len(t)
            aligned_true.append(t + [-1]*pad_len)  # -1 = padding
            aligned_pred.append(p + [-1]*pad_len)
    elif orient == "right":
        for t, p in zip(y_true_list, y_pred_list):
            pad_len = max_len - len(t)
            aligned_true.append([-1]*pad_len + t)
            aligned_pred.append([-1]*pad_len + p)

    aligned_true = np.array(aligned_true)
    aligned_pred = np.array(aligned_pred)

    # All labels
    labels = sorted({lab for seq in y_true_list for lab in seq})
    num_classes = len(labels)

    diagonals_per_class = np.full((max_len, num_classes), np.nan)

    for pos in range(max_len):
        true_col = aligned_true[:, pos]
        pred_col = aligned_pred[:, pos]

        mask = true_col != -1
        true_vals = true_col[mask].tolist()
        pred_vals = pred_col[mask].tolist()

        if not true_vals:
            continue
        
        if len(true_vals) < 10:
            continue

        cm = confusion_matrix(true_vals, pred_vals, labels=labels, normalize="true")
        diagonals_per_class[pos, :] = np.diag(cm)

    return diagonals_per_class, labels

# %%
# ----- ----- ----- ----- ----- cosine similarity heatmap ----- ----- ----- ----- ----- #
probes_norm = probes / probes.norm(dim=0, keepdim=True)
random_probes_norm = random_probes / random_probes.norm(dim=0, keepdim=True)

probe_cossim = einops.einsum(
    probes_norm,
    probes_norm,
    "d_model options1, d_model options2 -> options1 options2",
)

# random_probe_cossim = einops.einsum(
#     random_probes_norm,
#     random_probes_norm,
#     "d_model options1, d_model options2 -> options1 options2",
# )
plt.figure(figsize=(6,5))

sns.heatmap(probe_cossim, annot=True, cmap="coolwarm", vmin=-1, vmax=1, square=True,
            xticklabels=[f"Probe {options[i]}" for i in range(len(options))],
            yticklabels=[f"Probe {options[i]}" for i in range(len(options))])
plt.title("Cosine Similarity Between Columns")
# plt.show()
plt.tight_layout()
plt.savefig(BASE_PATH / "figures" / "probe_cossim.png", dpi=600, bbox_inches='tight')

# %%
# ----- ----- ----- ----- ----- cosine similarity to unembed heatmap ----- ----- ----- ----- ----- #
# TransformerLens model
# tf_model = HookedTransformer.from_pretrained_no_processing("meta-llama/Llama-3.1-8B")
# state_dict = tl_utils.download_file_from_hf("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "tl_model.pth")
# tf_model.load_state_dict(state_dict)
# tl_model = NNsight(tf_model)

W_U = model.lm_head.weight.detach().to(device)
W_U_interested = W_U[token_id_interested, :]
W_U_interested_norm = W_U_interested / W_U_interested.norm(dim=1, keepdim=True)

probe_unembed_cossim = einops.einsum(
    probes_norm,
    W_U_interested_norm,
    "d_model options1, options2 d_model -> options1 options2",
)

plt.figure(figsize=(6,5))
sns.heatmap(probe_unembed_cossim, annot=True, cmap="coolwarm", vmin=-1, vmax=1, square=True,
            xticklabels=[f"Token {options[i]}" for i in range(len(options))],
            yticklabels=[f"Probe {options[i]}" for i in range(len(options))])
plt.title("Cosine Similarity Between Probe Directions and Unembed Directions")
# plt.show()
plt.tight_layout()
plt.savefig(BASE_PATH / "figures" / "probe_unembed_cossim.png", dpi=600, bbox_inches='tight')

# %%
# ----- ----- ----- ----- ----- last token probe direction ----- ----- ----- ----- ----- #
layer = 31
num_samples_max = 6000
all_probes_data = {}
for i in trange(num_samples_max):
    with open(BASE_PATH / "cot_data" / f"mmlu_results_batch_{i}.pkl", "rb") as f:
        result = pickle.load(f)
    
    if (result['finish_reason'] != 'finish') or ("</think>" not in result['text']):
        continue

    with open(BASE_PATH / "cot_activations" / f"layer{layer}" / f"mmlu_activations_batch_{i}.pkl", "rb") as f:
        activations = pickle.load(f)

    with open(BASE_PATH / "cot_anthropic_answer_Sonnet" / f"mmlu_llm_answer_batch_{i}.pkl", "rb") as f:
        answer = pickle.load(f)

    if (answer == "UNKNOWN"):
        continue

    data = result['question']
    query = prompt_template.format(
        question=data["question"],
        choice_text="\n".join(
            f"{choice_list[idx]}. {text}" for idx, text in enumerate(data["choices"])
        )
    )
    all_text = query + result['text']
    query_tokens = model.tokenizer(query, padding=True, return_tensors="pt")['input_ids']
    all_tokens = model.tokenizer(all_text, padding=True, return_tensors="pt")['input_ids']

    query_pos = query_tokens.shape[1]
    end_thinking_pos = (all_tokens == end_thinking_token_id).nonzero(as_tuple=True)[1][0]

    act_proj_probe = einops.einsum(
        activations[0, (end_thinking_pos+1):, :].to(device),
        probes,
        "pos d_model, d_model d_latent -> pos d_latent"
    )

    act_proj_probe_random = einops.einsum(
        activations[0, (end_thinking_pos+1):, :].to(device),
        random_probes,
        "pos d_model, d_model d_latent -> pos d_latent"
    )

    act_proj_probe_before_thinking = einops.einsum(
        activations[0, (query_pos+1):(end_thinking_pos+1), :].to(device),
        probes,
        "pos d_model, d_model d_latent -> pos d_latent"
    )
    act_proj_random_before_thinking = einops.einsum(
        activations[0, (query_pos+1):(end_thinking_pos+1), :].to(device),
        random_probes,
        "pos d_model, d_model d_latent -> pos d_latent"
    )

    data_entry = {
        "question_id": i,
        "llm_answer": choice_to_idx[answer],
        "correct_answer": result['question']['answer'],
        # "act_proj_probe": act_proj_probe,
        "probe_answer": torch.argmax(act_proj_probe, dim=-1),
        # "act_proj_random_probe": act_proj_probe_random,
        "random_probe_answer": torch.argmax(act_proj_probe_random, dim=-1),
        "probe_answer_before_thinking": torch.argmax(act_proj_probe_before_thinking, dim=-1),
        "random_probe_answer_before_thinking": torch.argmax(act_proj_random_before_thinking, dim=-1),
    }
    
    all_probes_data[i] = data_entry

# %%
# ----- ----- ----- ----- ----- confusion matrix after thinking ----- ----- ----- ----- ----- #
y_true = []
y_pred_probe = []
y_pred_random = []
for key, data_entry in all_probes_data.items():
    y_pred_probe_item = data_entry["probe_answer"]
    y_pred_random_item = data_entry["random_probe_answer"]
    
    y_true_item = [data_entry["llm_answer"]] * len(y_pred_probe_item)

    y_true.extend(y_true_item)
    y_pred_probe.extend(y_pred_probe_item.cpu().numpy().tolist())
    y_pred_random.extend(y_pred_random_item.cpu().numpy().tolist())

# y_true = [data_entry["llm_answer"] for _, data_entry in all_probes_data.items()]
# y_pred_probe = [data_entry["probe_answer"] for _, data_entry in all_probes_data.items()]
# y_pred_random = [data_entry["random_probe_answer"] for _, data_entry in all_probes_data.items()]

labels = sorted(set(y_true) | set(y_pred_probe) | set(y_pred_random))

cm_probe = confusion_matrix(y_true, y_pred_probe, labels=labels, normalize="true")
cm_random = confusion_matrix(y_true, y_pred_random, labels=labels, normalize="true")

# Shared color scale
# vmax = max(cm_probe.max(), cm_random.max())

# Plot side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(cm_probe, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[f"Probe {options[i]}" for i in labels],
            yticklabels=[f"Answer {options[i]}" for i in labels],
            ax=axes[0], cbar=False, square=True)
axes[0].set_title("Probe Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

sns.heatmap(cm_random, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[f"Probe {options[i]}" for i in labels],
            yticklabels=[f"Answer {options[i]}" for i in labels],
            ax=axes[1], cbar=True, square=True)
axes[1].set_title("Random Probe Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
fig.suptitle("Confusion Matrices After Thinking", y=1.05)

plt.tight_layout()
plt.savefig(BASE_PATH / "figures" / "confusion_matrices_probe_vs_random_after_thinking.png", dpi=600, bbox_inches='tight')

# %%
# ----- ----- ----- ----- ----- confusion matrix before thinking ----- ----- ----- ----- ----- #
y_true = []
y_pred_probe = []
y_pred_random = []
for key, data_entry in all_probes_data.items():
    y_pred_probe_item = data_entry["probe_answer_before_thinking"]
    y_pred_random_item = data_entry["random_probe_answer_before_thinking"]
    
    y_true_item = [data_entry["llm_answer"]] * len(y_pred_probe_item)

    y_true.extend(y_true_item)
    y_pred_probe.extend(y_pred_probe_item.cpu().numpy().tolist())
    y_pred_random.extend(y_pred_random_item.cpu().numpy().tolist())

# y_true = [data_entry["llm_answer"] for _, data_entry in all_probes_data.items()]
# y_pred_probe = [data_entry["probe_answer"] for _, data_entry in all_probes_data.items()]
# y_pred_random = [data_entry["random_probe_answer"] for _, data_entry in all_probes_data.items()]

labels = sorted(set(y_true) | set(y_pred_probe) | set(y_pred_random))

cm_probe = confusion_matrix(y_true, y_pred_probe, labels=labels, normalize="true")
cm_random = confusion_matrix(y_true, y_pred_random, labels=labels, normalize="true")

# Shared color scale
# vmax = max(cm_probe.max(), cm_random.max())

# Plot side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(cm_probe, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[f"Probe {options[i]}" for i in labels],
            yticklabels=[f"Answer {options[i]}" for i in labels],
            ax=axes[0], cbar=False, square=True)
axes[0].set_title("Probe Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

sns.heatmap(cm_random, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[f"Probe {options[i]}" for i in labels],
            yticklabels=[f"Answer {options[i]}" for i in labels],
            ax=axes[1], cbar=True, square=True)
axes[1].set_title("Random Probe Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")

fig.suptitle("Confusion Matrices while Thinking", y=1.05)

plt.tight_layout()
plt.savefig(BASE_PATH / "figures" / "confusion_matrices_probe_vs_random_while_thinking.png", dpi=600, bbox_inches='tight')

# %%
# # ----- ----- ----- ----- ----- accuracy pos ----- ----- ----- ----- ----- #
# # y_true = []
# # y_pred_probe = []
# # y_true_after = []
# # y_pred_probe_after = []
# # # y_pred_random = []
# # for key, data_entry in all_probes_data.items():
# #     y_pred_probe_item = data_entry["probe_answer_before_thinking"]
# #     # y_pred_random_item = data_entry["random_probe_answer_before_thinking"]
# #     y_true_item = [data_entry["llm_answer"]] * len(y_pred_probe_item)
# #     # after thinking
# #     y_pred_probe_item_after = data_entry["probe_answer"]
# #     y_true_item_after = [data_entry["llm_answer"]] * len(y_pred_probe_item_after)

# #     y_true.append(y_true_item)
# #     y_pred_probe.append(y_pred_probe_item.cpu().numpy().tolist())
# #     y_true_after.append(y_true_item_after)
# #     y_pred_probe_after.append(y_pred_probe_item_after.cpu().numpy().tolist())
# #     # y_pred_random.append(y_pred_random_item.cpu().numpy().tolist())

# # diag, labels = compute_aligned_diagonals(y_true, y_pred_probe, orient="right")
# # diag_after, labels_after = compute_aligned_diagonals(y_true_after, y_pred_probe_after, orient="right")

# # max_len_before = diag.shape[0]
# # # max_len_after = diag_after.shape[0]

# # diagonals_per_class = np.concatenate([diag, diag_after], axis=0)
# # max_len = diagonals_per_class.shape[0]
# # # 4. Plot accuracy per class vs. position
# # plt.figure(figsize=(8,5))
# # for i, label in enumerate(labels):
# #     plt.plot(range(max_len), diagonals_per_class[:, i], marker='o', label=f'Class {label}')

# # plt.axvline(x=max_len_before, color='r', linestyle='--', label='Thinking Ends')
# # plt.xlabel("Aligned Position (right-aligned)")
# # plt.ylabel("Accuracy")
# # plt.title("Per-class Accuracy vs. Position")
# # plt.ylim(0, 1.05)
# # # plt.xticks(range(max_len))
# # plt.grid(True)
# # plt.legend()
# # plt.tight_layout()
# # plt.savefig(BASE_PATH / "figures" / "accuracy_per_class_vs_position.png", dpi=600, bbox_inches='tight')


# %%
# ----- ----- ----- ----- ----- last token probe direction ----- ----- ----- ----- ----- #
# num_samples_max = 6000
# # for i in trange(num_samples_max):
# # i = torch.randint(high=num_samples_max, size=(1,)).item()
# # i = 935
# # print(i)
for i in [_ for _ in range(10)] + [1401, 1643, 2300, 3015, 3236, 4716, 4809]:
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

    end_sentense_pos = torch.where(all_tokens == end_sentense_token_id)[0]
    end_thinking_pos = (all_tokens == end_thinking_token_id).nonzero(as_tuple=True)[0]

    # probe
    with open(BASE_PATH / "act_proj_probe_sentence-6000-6" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        sentense_act = pickle.load(f)
    act_proj_probe = sentense_act['act_proj_probe'].cpu()
    act_proj_probe_sm = torch.softmax(act_proj_probe, dim=-1)

    # # random probe
    # with open(BASE_PATH / "act_proj_random_probe_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
    #     sentense_act_random = pickle.load(f)
    # act_proj_random = sentense_act_random['act_proj_probe'].cpu()
    # act_proj_random_sm = torch.softmax(act_proj_random, dim=-1)

    # force answer
    with open(BASE_PATH / "force_answer_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        force_answer_act = pickle.load(f)
    force_ans_logits = force_answer_act['logits_interested'].to(device="cpu", dtype=torch.float32)
    force_ans_logits_sm = torch.softmax(force_ans_logits, dim=-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for idx in range(len(choice_list)):
        axes[0].plot(act_proj_probe[:, idx], label=f"Probe {choice_list[idx]}")
        axes[1].plot(force_ans_logits[:, idx], label=f"Answer {choice_list[idx]}")
    for ax in axes:
        ax.axvline(x=(end_sentense_pos < end_thinking_pos).sum().item()-0.5, color='black', linestyle='--', label='End of Thinking')
    
    axes[0].legend()
    axes[0].set_xlabel("Sentence Position")
    axes[0].set_ylabel("Projection on Probe Direction")
    axes[0].set_title("Probe Activations at Each Token Position")
    # axes[1].set_title("Random Probe Activations at Each Token Position")
    axes[1].legend()
    axes[1].set_xlabel("Sentence Position")
    axes[1].set_ylabel("A,B,C,D Logits")
    axes[1].set_title("Force Answer Logits at Each Token Position")
    plt.tight_layout()

    # plt.figure(figsize=(6, 4))
    # for idx in range(len(choice_list)):
    #     plt.plot(end_sentense_pos, act_proj_probe[:, idx], label=f"Answer {choice_list[idx]}")

    # plt.axvline(x=end_thinking_pos, color='r', linestyle='--', label='End of Thinking')
    # plt.xlabel("Token Position")
    # plt.ylabel("Probe Activation")
    # plt.title("Probe Activations at Each Token Position")
    # plt.legend()

    plt.savefig(BASE_PATH / "figures" / "logits_over_sentences" / f"probe_force_comparison_{i}.png", dpi=600)

# %%
probe_dict_mapping = {
    "0-1": "Direction A - B",
    "0-2": "Direction A - C",
    "0-3": "Direction A - D",
    "1-0": "Direction B - A",
    "1-2": "Direction B - C",
    "1-3": "Direction B - D",
    "2-0": "Direction C - A",
    "2-1": "Direction C - B",
    "2-3": "Direction C - D",
    "3-0": "Direction D - A",
    "3-1": "Direction D - B",
    "3-2": "Direction D - C",
}

# ----- ----- ----- ----- ----- intervention ----- ----- ----- ----- ----- #
for i in [_ for _ in range(10)] + [1401, 1643, 2300, 3015, 3236, 4716, 4809]:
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

    end_sentense_pos = torch.where(all_tokens == end_sentense_token_id)[0]
    end_thinking_pos = (all_tokens == end_thinking_token_id).nonzero(as_tuple=True)[0]

    # force answer
    with open(BASE_PATH / "intervention_results" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        intervention_entry = pickle.load(f)
    probe_keys = intervention_entry["probe_keys"]
    intervention_dict = intervention_entry["intervention_dict"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4), sharey=True)
    for i_key, probe_key in enumerate(probe_keys):
        intervention_act = intervention_dict[probe_key]
        intervention_act = intervention_act.to(device="cpu", dtype=torch.float32)

        for idx in range(len(choice_list)):
            axes[i_key].plot(intervention_act[:, idx], label=f"Answer {choice_list[idx]}")
            
        axes[i_key].axvline(x=(end_sentense_pos < end_thinking_pos).sum().item()-0.5, color='black', linestyle='--', label='End of Thinking')
            # ax.set_ylabel("Activation")
        axes[i_key].set_xlabel("Sentence Position")
        axes[i_key].set_ylabel("A,B,C,D Logits")
        axes[i_key].set_title(f"Force Answer Logits with Intervention {probe_dict_mapping[probe_key]}")

    axes[-1].legend()
    # axes[0].set_xlabel("Token Position")
    # axes[0].set_ylabel("Projection on Probe Direction")
    # axes[0].set_title("Probe Activations at Each Token Position")
    # # axes[1].set_title("Random Probe Activations at Each Token Position")
    # axes[1].set_xlabel("Token Position")
    # axes[1].set_ylabel("A,B,C,D Logits")
    # axes[1].set_title("Force Answer Logits at Each Token Position")
    plt.tight_layout()

    # plt.figure(figsize=(6, 4))
    # for idx in range(len(choice_list)):
    #     plt.plot(end_sentense_pos, act_proj_probe[:, idx], label=f"Answer {choice_list[idx]}")

    # plt.axvline(x=end_thinking_pos, color='r', linestyle='--', label='End of Thinking')
    # plt.xlabel("Token Position")
    # plt.ylabel("Probe Activation")
    # plt.title("Probe Activations at Each Token Position")
    # plt.legend()

    plt.savefig(BASE_PATH / "figures" / "intervention" / f"force_comparison_{i}.png", dpi=600)


# %%
# ----- ----- ----- ----- ----- accuracy pos ----- ----- ----- ----- ----- #
all_probes_data = {}
for i in trange(6000):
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

    end_sentense_pos = torch.where(all_tokens == end_sentense_token_id)[0]
    end_thinking_pos = (all_tokens == end_thinking_token_id).nonzero(as_tuple=True)[0]

    # probe
    with open(BASE_PATH / "act_proj_probe_sentence-6000-6" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        sentense_act = pickle.load(f)
    act_proj_probe = sentense_act['act_proj_probe'].cpu()
    probe_answer = torch.argmax(act_proj_probe, dim=-1)

    # force answer
    with open(BASE_PATH / "force_answer_sentence" / f"mmlu_logits_interests_batch_{i}.pkl", "rb") as f:
        force_answer_act = pickle.load(f)
    force_ans_logits = force_answer_act['logits_interested'].to(device="cpu", dtype=torch.float32)
    force_ans_answer = torch.argmax(force_ans_logits, dim=-1)

    sentences_before_thinking = (end_sentense_pos < end_thinking_pos).nonzero(as_tuple=True)[0][-1] + 1
    data_entry = {
        "question_id": i,
        "llm_answer": choice_to_idx[answer],
        "correct_answer": result['question']['answer'],
        "probe_answer": probe_answer[sentences_before_thinking:],
        "probe_answer_before_thinking": probe_answer[:sentences_before_thinking],
        "force_ans_answer": force_ans_answer[sentences_before_thinking:],
        "force_ans_answer_before_thinking": force_ans_answer[:sentences_before_thinking],
    }
    
    all_probes_data[i] = data_entry

# %%
y_true = []
y_pred_probe = []
y_true_after = []
y_pred_probe_after = []
# y_pred_random = []
for key, data_entry in all_probes_data.items():
    y_pred_probe_item = data_entry["probe_answer_before_thinking"]
    # y_pred_random_item = data_entry["random_probe_answer_before_thinking"]
    y_true_item = [data_entry["llm_answer"]] * len(y_pred_probe_item)
    # after thinking
    y_pred_probe_item_after = data_entry["probe_answer"]
    y_true_item_after = [data_entry["llm_answer"]] * len(y_pred_probe_item_after)

    y_true.append(y_true_item)
    y_pred_probe.append(y_pred_probe_item.cpu().numpy().tolist())
    y_true_after.append(y_true_item_after)
    y_pred_probe_after.append(y_pred_probe_item_after.cpu().numpy().tolist())
    # y_pred_random.append(y_pred_random_item.cpu().numpy().tolist())

diag, labels = compute_aligned_diagonals(y_true, y_pred_probe, orient="right")
# one_row = np.any(np.abs(diag - 1)<1e-5, axis=1)
# last_one_row = np.where(one_row)[0][-1] if np.any(one_row) else -1
# diag = diag[last_one_row+1:]
diag = diag[~np.isnan(diag).any(axis=1)]

diag_after, labels_after = compute_aligned_diagonals(y_true_after, y_pred_probe_after, orient="left")
# zero_row = np.any(np.abs(diag_after)<1e-5, axis=1)
# first_zero_row = np.where(zero_row)[0][0] if np.any(zero_row) else diag_after.shape[0]
# diag_after = diag_after[:first_zero_row]
diag_after = diag_after[~np.isnan(diag_after).any(axis=1)]

max_len_before = diag.shape[0]
# max_len_after = diag_after.shape[0]

diagonals_per_class = np.concatenate([diag, diag_after], axis=0)
max_len = diagonals_per_class.shape[0]
# 4. Plot accuracy per class vs. position
plt.figure(figsize=(8,5))
for i, label in enumerate(labels):
    plt.plot([i_x - max_len_before for i_x in range(max_len)], diagonals_per_class[:, i], label=f'Class {label}')

plt.axvline(x=0, color='black', linestyle='--', label='Thinking Ends')
plt.xlabel("Relative Sentence Position")
plt.ylabel("Consistency with Final Answer")
# plt.title("Per-class Accuracy vs. Sentence Position")
plt.ylim(0, 1.05)
# plt.xticks(range(max_len))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(BASE_PATH / "figures" / "accuracy_per_class_vs_sentence.png", dpi=600, bbox_inches='tight')

# %%
