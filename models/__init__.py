"""MLP construction and optimizer factories."""

from torch import nn, optim

from configs import MOMENTUM, WIDTHS


def build_model(dataset, architecture):
    widths = WIDTHS[dataset][architecture]
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        linear = nn.Linear(inputs, outputs)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if index < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def build_optimizer(name, parameters, lr):
    if name in {"SGD", "Momentum", "NAG"}:
        return optim.SGD(parameters, lr=lr, momentum=0 if name == "SGD" else MOMENTUM,
                         nesterov=name == "NAG")
    if name in {"Adam", "AMSGrad"}:
        return optim.Adam(parameters, lr=lr, amsgrad=name == "AMSGrad")
    return {"Adagrad": optim.Adagrad, "RMSprop": optim.RMSprop}[name](parameters, lr=lr)
