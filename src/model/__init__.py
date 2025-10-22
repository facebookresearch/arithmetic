from logging import getLogger
from src.model.entry import Transformer
import torch

logger = getLogger()


def build_model(params):
    model = Transformer(params).to(device=f"cuda:{params.rank}")
    model = torch.compile(model)
    return model
