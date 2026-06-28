import torch
import numpy as np
import os
import shutil
from torch import nn


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def save_checkpoints(state, is_best=None,
                     base_dir='checkpoints',
                     save_dir=None):
    if save_dir:
        save_dir = os.path.join(base_dir, save_dir)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    checkpoint = os.path.join(save_dir, 'checkpoint.pth.tar')
    torch.save(state, checkpoint)
    if is_best:
        best_model = os.path.join(save_dir, 'best_model.pth.tar')
        shutil.copyfile(checkpoint, best_model)

def save_loss(state,base_dir='Loss',save_dir=None):
    if save_dir:
        save_dir = os.path.join(base_dir, save_dir)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    loss_file = os.path.join(save_dir, 'loss.txt')
    with open(loss_file, 'a') as ff:
        ff.write(str(state))
        ff.write('\n')
        ff.close()


def _np_act_from_module(m):
    if isinstance(m, nn.Tanh):
        return "tanh"
    if isinstance(m, nn.ReLU):
        return "relu"
    if isinstance(m, nn.Sigmoid):
        return "sigmoid"
    if isinstance(m, nn.LeakyReLU):
        return f"leakyrelu:{float(m.negative_slope)}"
    if isinstance(m, nn.ELU):
        return f"elu:{float(m.alpha)}"
    if isinstance(m, nn.GELU):
        return "gelu"
    return None


def _apply_act(x, name):
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name.startswith("leakyrelu:"):
        slope = float(name.split(":")[1])
        return np.where(x > 0.0, x, slope * x)
    if name.startswith("elu:"):
        alpha = float(name.split(":")[1])
        return np.where(x > 0.0, x, alpha * (np.exp(x) - 1.0))
    if name == "gelu":
        from scipy.special import erf
        return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
    if name == "identity":
        return x
    raise ValueError(f"Unknown activation: {name}")


def extract_fnn_numpy(torch_model, dtype=np.float64):
    torch_model.eval()

    leaf_modules = []
    for m in torch_model.modules():
        if len(list(m.children())) == 0:
            leaf_modules.append(m)

    W_list, b_list, act_list = [], [], []

    for m in leaf_modules:
        if isinstance(m, nn.Linear):
            W_list.append(m.weight.detach().cpu().numpy().astype(dtype, copy=True))
            b_list.append(m.bias.detach().cpu().numpy().astype(dtype, copy=True))
        else:
            act_name = _np_act_from_module(m)
            if act_name is not None:
                act_list.append(act_name)

    L = len(W_list)

    if len(act_list) > L - 1:
        act_list = act_list[:L - 1]
    elif len(act_list) < L - 1:
        act_list = act_list + ["identity"] * (L - 1 - len(act_list))

    return W_list, b_list, act_list


def fnn_forward_numpy(x, W, b, acts):
    y = x
    L = len(W)

    for i in range(L):
        y = W[i] @ y + b[i]
        if i < L - 1:
            y = _apply_act(y, acts[i])

    return y