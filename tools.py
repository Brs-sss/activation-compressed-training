import torch
import torch.nn as nn
from modules import LinearCompressed, AttentionCompressed
from transformers.models.llama.modeling_llama import LlamaAttention

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def copy_parameters(tar, src):
    for param_name, src_param in src.named_parameters():
        tar_param = tar
        for name in param_name.split('.'):
            tar_param = getattr(tar_param, name)
        assert (tar_param is None) == (src_param is None), \
        f"Incompatible value assignment for {param_name}"
        # print(name, tar_param.dtype, src_param.dtype)
        tar_param = tar_param.to(device=src_param.device, dtype=src_param.dtype)
        # print(name, tar_param.dtype, src_param.dtype)
        if tar_param is not None:
            tar_param.data.copy_(src_param.data)

        # print(name, tar_param.dtype, src_param.dtype)
        assert tar_param.dtype == src_param.dtype


def replace_all(model):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            # Replace the nn.Linear with LinearBitBP
            param = next(module.parameters())
            compressed = LinearCompressed(module.in_features, module.out_features, module.bias is not None)
            copy_parameters(compressed, module)
            setattr(model, name, compressed)

        elif isinstance(module, LlamaAttention):
            # Replace the CausualSelfAttention with the version in BitBP
            compressed = AttentionCompressed(module.config, module.layer_idx)
            copy_parameters(compressed, module)
            setattr(model, name, compressed)
            replace_all(compressed)

        else:
            # Recursively apply this function to children modules
            replace_all(module)


def print_all(logger, model, depth):
    for name, module in model.named_children():
        logger.info("  " * depth + "- Type: " + type(module).__name__ + "; Name: " + name)
        print_all(logger, module, depth + 1)


if __name__ == '__main__':
    pass