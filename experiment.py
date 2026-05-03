"""
setup code
"""

# %%
import math
import os
import sys

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import datasets
import einops
from matplotlib.style import use
import numpy as np
from safetensors import torch
import torch as t
import torch.nn as nn
from torchgen import model
import wandb

from jaxtyping import Float, Int
from rich import print as rprint
from rich.table import Table
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.notebook import tqdm

import transformers
from transformer_lens import HookedTransformer
from transformer_lens.utils import gelu_new, tokenize_and_concatenate
from transformers import GPT2TokenizerFast
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

device = t.device(
    "mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu"
)
print(f"Using device: {device} \n")

#model.eval()


# %%
def residual_stream_logit_lens(input_text: str, mdl: HookedTransformer, n_tokens: int = 10) -> go.Figure:
    """
    For a given model, autoregressively generates n_tokens, then runs a single forward
    pass over the full sequence (input + generated) and plots a logit lens heatmap.

    x-axis = token positions (input tokens + generated tokens), labels on top and bottom
    y-axis = residual stream components (embed, attn_0, mlp_0, ...)
    Color  = logit assigned to the correct next token (light yellow → dark green)
    Text   = top-1 predicted token string at each (component, position)
    """
    model_name = mdl.cfg.model_name
    n_layers = mdl.cfg.n_layers
    tokens = mdl.to_tokens(input_text, prepend_bos=False).to(device)
    seq_len = tokens.shape[1] #shape = (batch, sequence_length)

    # Component labels: embed, then for each layer: attn_L, mlp_L
    component_labels = ["embed"]
    for layer in range(n_layers):
        component_labels.append(f"attn_{layer}")
        component_labels.append(f"mlp_{layer}")

    # Step 1: Autoregressively generate n_tokens (greedy)
    with t.inference_mode():
        current_tokens = tokens.clone()
        for _ in range(n_tokens):
            logits_gen = mdl(current_tokens)
            next_id = logits_gen[0, -1].argmax(dim=-1).item()
            next_id_list = logits_gen[0, -1].topk(10).indices.tolist()
            print(f"Generated tokens topk 10: {mdl.tokenizer.batch_decode([next_id_list])}")
            current_tokens = t.cat(
                [current_tokens, t.tensor([[next_id]], device=device)], dim=-1
            )

        # Step 2: Single forward pass with full sequence (causal masking makes this equivalent)
        full_tokens = current_tokens  # (1, seq_len + n_tokens)
        total_positions = full_tokens.shape[1]
        logits_full, cache = mdl.run_with_cache(full_tokens)

        W_U = mdl.W_U  # (d_model, d_vocab)
        b_U = mdl.b_U  # (d_vocab,)

        # Build position labels (x-axis)
        position_labels = []
        for i in range(total_positions):
            tok_str = mdl.tokenizer.decode([full_tokens[0, i].item()])
            prefix = "in" if i < seq_len else "gen"
            position_labels.append(f"{prefix}:{repr(tok_str)}")

        # Build target token ids: position i should predict token at i+1
        # Last position has no target — use its own argmax prediction
        target_ids = full_tokens[0, 1:].tolist()  # length = total_positions - 1

        # For each component, project residual stream → vocab, get top token + target logit
        logit_matrix = []   # (n_components, n_positions)
        text_matrix = []    # (n_components, n_positions)

        for comp_label in component_labels:
            if comp_label == "embed":
                resid_pre = cache["resid_pre", 0][0]  # (seq, d_model)
                resid = mdl.blocks[0].ln1(resid_pre)
            elif comp_label.startswith("attn_"):
                layer = int(comp_label.split("_")[1])
                resid_mid = cache["resid_mid", layer][0]
                resid = mdl.blocks[layer].ln2(resid_mid)
            else:  # mlp_
                layer = int(comp_label.split("_")[1])
                resid_post = cache["resid_post", layer][0]
                if layer < n_layers - 1:
                    resid = mdl.blocks[layer + 1].ln1(resid_post)
                else:
                    resid = mdl.ln_final(resid_post)
            '''
            if comp_label != "embed" and comp_label.startswith("attn_"):
                attn_out = cache["attn_out", layer]  # (batch, seq, d_model)

                # Apply the Logit Lens JUST to the attention output
                # (Because this isn't the residual stream, we don't use LayerNorm here, 
                # we just multiply it directly by W_U to see its "votes")
                # note this is a very rough approximation to the attention output's contribution 
                # to the final logits, since it ignores the value projection and the fact that this 
                # isn't in residual stream form, but it can still be interesting to see what the attention output alone is "voting" for at each position
                attn_votes = attn_out[0, :, :] @ mdl.W_U #shape of attn_votes = (seq, d_vocab)
                #decode and print the top 5 tokens from the attention output alone
                for each_seq_pos in range(attn_votes.shape[0]):
                    topk_ids = attn_votes[each_seq_pos].topk(5).indices.tolist()
                    topk_tokens = mdl.tokenizer.batch_decode([topk_ids])
                    print(f"Attention output votes at token {mdl.tokenizer.decode([full_tokens[0, each_seq_pos].item()])} alone at layer {layer}: {topk_tokens}")
                    
            '''
            # Project all positions through the unembedding: (seq, d_vocab)
            vocab_logits = resid @ W_U + b_U
            top_ids = vocab_logits.argmax(dim=-1)  # (seq,)

            logits_row = []
            tokens_row = []
            for pos in range(total_positions):
                # Top predicted token string at this (component, position)
                top_str = mdl.tokenizer.decode([top_ids[pos].item()])
                tokens_row.append(repr(top_str).strip("'"))

                # Logit of the correct next token (color value)
                if pos < total_positions - 1:
                    logits_row.append(vocab_logits[pos, target_ids[pos]].item())
                else:
                    # Last position: use max logit as there's no ground truth next token
                    logits_row.append(vocab_logits[pos].max().item())

            logit_matrix.append(logits_row)
            text_matrix.append(tokens_row)

    logit_np = np.array(logit_matrix)  # (n_components, n_positions)
    normalized_logit_np = (logit_np - logit_np.min()) / (logit_np.max() - logit_np.min() + 1e-8)
    text_np = np.array(text_matrix)

    generated_text = mdl.tokenizer.decode(full_tokens[0].tolist())
    print(f"[{model_name}] Generated: {generated_text}")

    # Yellow-to-green color scale
    yellow_green_scale = [
        [0.0, "rgb(255, 255, 210)"],
        [0.25, "rgb(200, 230, 150)"],
        [0.5, "rgb(140, 200, 80)"],
        [0.75, "rgb(50, 150, 50)"],
        [1.0, "rgb(0, 80, 0)"],
    ]

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=normalized_logit_np,
        x=position_labels,
        y=component_labels,
        text=text_np,
        texttemplate="%{text}",
        textfont_size=8,
        colorscale=yellow_green_scale,
        colorbar=dict(title="Logit"),
    ))
    # Add top x-axis labels as annotations above the plot
    annotations = []
    for i, label in enumerate(position_labels):
        annotations.append(dict(
            x=i,
            y=1.0,
            xref="x",
            yref="paper",
            text=label,
            showarrow=False,
            textangle=0,
            font=dict(size=10),
            xanchor="left",
            yanchor="bottom",
        ))
    fig.update_layout(
        title=f"Logit Lens: {model_name}",
        yaxis_title="Component",
        xaxis=dict(
            title="Token Position",
            tickangle=0,
            side="bottom",
        ),
        annotations=annotations,
        margin=dict(t=150),
        height=max(600, len(component_labels) * 22 + 350),
        width=max(1000, total_positions * 80 + 200),
    )

    return fig


# %%
model_names = ["gpt2-small"]#, "gpt2-medium", "gpt2-large", "gpt2-xl"]

#%%
for model_name in model_names:
    model = HookedTransformer.from_pretrained(model_name, device=device, fold_ln=True)
    # Lets get the top 5 predicttion strings to complete
    # the reference_text above

    reference_text = "Chapter ONE: THE BOY WHO"
    text = reference_text
    tokens = model.to_tokens(text, prepend_bos=False).to(device)

    #Get the first next token prediction
    logits = model(tokens)
    next_token_id = logits[0, -1].topk(5).indices
    next_char = model.tokenizer.batch_decode(next_token_id.cpu().tolist())
    print("** [*] Predictions for model ", model.__class__.__name__)

    # for each of the top 5 predicted tokens, we will generate text until 
    # we hit a newline character, and print the generated text

    # t.no_grad() is a context manager that disables gradient calculation, 
    # which is useful for inference to save memory and computations. 
    with t.inference_mode():
        for each_token,each_token_id in list(zip(next_char,next_token_id.tolist())):
            tokens = model.to_tokens(reference_text, prepend_bos=False).to(device)
            tokens = t.cat([tokens, model.to_tokens(each_token,prepend_bos=False).to(device)], dim=-1)
            tokens_per = tokens
            for _ in tqdm(range(100)):
                logits = model(tokens_per)
                next_token_id = logits[0, -1].argmax(dim=-1)
                next_char = model.tokenizer.decode([next_token_id.item()])
                if "\n" in next_char:
                    break
                tokens_per = t.cat([tokens_per, (next_token_id.unsqueeze(0).unsqueeze(0)).to(device)], dim=-1)

            text = model.tokenizer.decode(tokens_per[0].tolist())
            print(f'{text}\n')
    
    print("\n\n\n")

    # Free GPU memory before loading next model
    del model
    t.cuda.empty_cache()

#%%
logit_lens_results = []
model_name = "gpt2-small"
model = HookedTransformer.from_pretrained(model_name, device=device, fold_ln=True)

with t.inference_mode():
    # Run the logit lens analysis for this model
    logit_lens_results.append(residual_stream_logit_lens("The cat sat on the mat. The Cat", model, n_tokens=3))
    # Free GPU memory before loading next model
# Show all logit lens figures
for fig in logit_lens_results:
    fig.show()
del model
t.cuda.empty_cache()
#%%


# %%
'''
free up GPU memory after all experiments
'''
import gc
# Clear any existing models from GPU memory
for var_name in list(globals().keys()):
    obj = globals()[var_name]
    if isinstance(obj, (HookedTransformer, nn.Module)):
        del obj
gc.collect()
t.cuda.empty_cache()
print(f"Free GPU memory: {t.cuda.mem_get_info()[0] / 1e9:.2f} GB")
# %%
