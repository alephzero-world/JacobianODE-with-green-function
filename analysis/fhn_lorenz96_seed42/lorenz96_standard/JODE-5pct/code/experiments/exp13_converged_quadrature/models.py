"""Portable flat layout, with each method's own hidden architecture and activation."""
import math
import numpy as np
import torch
from torch import nn


def architecture(arm):
    if arm=='jacobianode':return [64,64],4,'silu'
    if arm=='stiff_neuralode':return [29]*6,2,'gelu_tanh'
    raise ValueError(arm)


def layers(arm):
    hidden,outputs,_=architecture(arm)
    return list(zip([2]+hidden,hidden+[outputs]))


def initial_parameters(seed,arm):
    rng=np.random.default_rng(seed);parts=[]
    for ins,outs in layers(arm):
        bound=1/math.sqrt(ins) if arm=='jacobianode' else math.sqrt(6/(ins+outs))
        weight=rng.uniform(-bound,bound,(outs,ins))
        bias=rng.uniform(-bound,bound,outs) if arm=='jacobianode' else np.zeros(outs)
        parts.extend((weight.reshape(-1,order='F'),bias))
    return np.concatenate(parts)


class FlatMLP(nn.Module):
    def __init__(self,seed=42,arm='jacobianode'):
        super().__init__();self.arm=arm
        self.hidden,self.outputs,self.activation=architecture(arm)
        self.theta=nn.Parameter(torch.tensor(initial_parameters(seed,arm),dtype=torch.float64))

    def forward(self,state):
        offset=0;value=state
        for index,(ins,outs) in enumerate(layers(self.arm)):
            count=ins*outs;weight=self.theta[offset:offset+count].reshape(ins,outs).T;offset+=count
            bias=self.theta[offset:offset+outs];offset+=outs
            value=torch.nn.functional.linear(value,weight,bias)
            if index<len(self.hidden):
                value=(torch.nn.functional.silu(value) if self.activation=='silu' else torch.nn.functional.gelu(value,approximate='tanh'))
        return value


def set_parameters(model,theta):
    with torch.no_grad():model.theta.copy_(torch.as_tensor(theta,dtype=torch.float64))
