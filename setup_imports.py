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

#import datasets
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

# HF login
from huggingface_hub import login
login(token="*CHANGE THIS*")

if not(__name__ == "__main__"):
    print("[*] Imports done!")
# %%
