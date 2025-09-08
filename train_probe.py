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
device = "cuda:0" if torch.cuda.is_available() else "cpu"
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
    
    data_dir = BASE_PATH / "cot_data/"
    activation_dir = BASE_PATH / "cot_activations/" / f"layer{layer}"
    answer_dir = BASE_PATH / "cot_anthropic_answer_Sonnet/"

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

def construct_dataloader(
    data_dict,
    batch_size: int,
    shuffle: bool = True,
):
    # data_dict = construct_dataset(
    #     model,
    #     num_samples_max,
    #     end_thinking_token_id,
    #     layer,
    #     save_path,
    # )

    all_activations = []
    all_answers = []

    for key in sorted(data_dict.keys()):
        all_activations.append(data_dict[key]["activation"])
        one_answer = data_dict[key]["llm_answer"]
        all_answers += [one_answer] * data_dict[key]["activation"].shape[0]
    
    X = torch.cat(all_activations, dim=0)
    y = torch.tensor(all_answers)

    # dataset = TensorDataset(X, y)
    # dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    # return dataloader, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(y_train, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                                torch.tensor(y_test, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, test_loader

# %%
@dataclass
class ProbeTrainingArgs:
    hidden_size: int = 4096
    options: int = 4 # Number of answer choices (A, B, C, D)

    # Hyperparams for optimizer
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.01

    # Saving & logging
    use_wandb: bool = False
    wandb_project: str | None = "CoT-ABCD-probe"
    wandb_name: str | None = "trial-1"

    def setup_linear_probe(self):
        linear_probe = torch.randn(self.hidden_size, self.options, device=device) / np.sqrt(
            self.hidden_size
        )
        linear_probe.requires_grad = True
        linear_probe.to(device)
        return linear_probe

# %%
class LinearProbeTrainer:
    def __init__(self, args: ProbeTrainingArgs):
        self.args = args
        self.linear_probe = args.setup_linear_probe()
        self.criterion = torch.nn.CrossEntropyLoss()

    def training_step(self, batch_X, batch_y):
        probe_logits = einops.einsum(
            batch_X, self.linear_probe, "batch hidden, hidden options -> batch options"
        )
        # probe_probs = probe_logits.softmax(-1)
        # loss = self.criterion(probe_probs, batch_y)       

        probe_logprobs = probe_logits.log_softmax(-1)
        correct_probe_logprobs = probe_logprobs[torch.arange(batch_y.size(0)), batch_y]
        loss = -correct_probe_logprobs.mean()

        if self.args.use_wandb:
            wandb.log(dict(loss=loss.item()), step=self.step)
        self.step += 1

        return loss

    def train(self, train_loader, test_loader):
        self.step = 0
        if self.args.use_wandb:
            wandb.login(key = "KEY")
            wandb.init(project=self.args.wandb_project, name=self.args.wandb_name, config=self.args)

        optimizer = torch.optim.AdamW(
            [self.linear_probe],
            lr=self.args.lr,
            betas=self.args.betas,
            weight_decay=self.args.weight_decay,
        )

        for epoch in range(self.args.epochs):
            # self.linear_probe.train()
            # print(f"Epoch {epoch + 1}/{self.args.epochs}")
            for batch_X, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}"):
                torch.cuda.empty_cache()
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                optimizer.zero_grad()
                loss = self.training_step(batch_X, batch_y)
                loss.backward()
                optimizer.step()
            
            # self.linear_probe.eval()
            self.evaluate(test_loader)
    
    def evaluate(self, test_loader):
        total = 0
        correct = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                torch.cuda.empty_cache()
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                probe_logits = einops.einsum(
                    batch_X, self.linear_probe, "batch hidden, hidden options -> batch options"
                )
                predictions = probe_logits.argmax(dim=-1)
                total += batch_y.size(0)
                correct += (predictions == batch_y).sum().item()
        
        accuracy = correct / total
        print(f"Test Accuracy: {accuracy:.4f}")
        if self.args.use_wandb:
            wandb.log(dict(test_accuracy=accuracy), step=self.step)
        return accuracy

# %%
def main():    
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    model = LanguageModel(model_name, device_map="cpu", dispatch=True)

    hidden_size = model.config.hidden_size

    args = ProbeTrainingArgs(
        hidden_size=hidden_size,
        options=4,
        epochs=200,
        batch_size=1024,
        lr=1e-4,
        betas=(0.9, 0.99),
        weight_decay=0.1,
        use_wandb=True,
        wandb_name="trial-6000-6",
    )

    num_samples_max = 6000
    end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
    # token_before_thinking = -1
    layer = 31
    save_path = BASE_PATH / "train_probe_data"

    data_dict = construct_dataset(
        model,
        num_samples_max,
        end_thinking_token_id,
        layer,
        save_path,
    )
    train_loader, test_loader = construct_dataloader(
        data_dict,
        batch_size=args.batch_size,
        shuffle=True,
    )
    # del data_dict

    # train_test_split(X, y, test_size=0.2, random_state=42)

    trainer = LinearProbeTrainer(args)
    trainer.train(train_loader, test_loader)

    torch.save(trainer.linear_probe, BASE_PATH / "probes" / f"linear_probe_layer{layer}_{args.wandb_name}.pt")
    print("Training complete and model saved.")
    # return trainer

# %%
# def main_random_probe():    
#     model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
#     model = LanguageModel(model_name, device_map="cpu", dispatch=True)

#     hidden_size = model.config.hidden_size

#     args = ProbeTrainingArgs(
#         hidden_size=hidden_size,
#         options=4,
#         epochs=200,
#         batch_size=1024,
#         lr=1e-3,
#         betas=(0.9, 0.99),
#         weight_decay=0.01,
#         use_wandb=False,
#         wandb_name="random",
#     )

#     layer = 31
#     save_path = BASE_PATH / "train_probe_data/"

#     trainer = LinearProbeTrainer(args)

#     torch.save(trainer.linear_probe, BASE_PATH / "probes" / f"linear_probe_layer{layer}_{args.wandb_name}.pt")
#     print("Training complete and model saved.")

# %%
# def main():
#     model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
#     model = LanguageModel(model_name, device_map="cpu", dispatch=True)

#     hidden_size = model.config.hidden_size

#     args = ProbeTrainingArgs(
#         hidden_size=hidden_size,
#         options=4,
#         epochs=200,
#         batch_size=1024,
#         lr=1e-4,
#         betas=(0.9, 0.99),
#         weight_decay=0.1,
#         use_wandb=True,
#         wandb_name="trial-9000-1",
#     )

#     end_thinking_token_id = model.tokenizer.convert_tokens_to_ids("</think>")
#     # token_before_thinking = -1
#     layer = 31

#     num_samples_max = 3000
#     save_path = BASE_PATH / "train_probe_test_data"
#     data_dict_test = construct_dataset(
#         model,
#         num_samples_max,
#         end_thinking_token_id,
#         layer,
#         save_path,
#         tag="test",
#     )

#     num_samples_max = 6000
#     save_path = BASE_PATH / "train_probe_data"
#     data_dict = construct_dataset(
#         model,
#         num_samples_max,
#         end_thinking_token_id,
#         layer,
#         save_path,
#     )

#     data_dict_combine = {**data_dict, **data_dict_test}

#     train_loader, test_loader = construct_dataloader(
#         data_dict,
#         batch_size=args.batch_size,
#         shuffle=True,
#     )
#     # del data_dict

#     # train_test_split(X, y, test_size=0.2, random_state=42)

#     trainer = LinearProbeTrainer(args)
#     trainer.train(train_loader, test_loader)

#     torch.save(trainer.linear_probe, BASE_PATH / "probes" / f"linear_probe_layer{layer}_{args.wandb_name}.pt")
#     print("Training complete and model saved.")
#     # return trainer

# %%
if __name__ == "__main__":
    main()