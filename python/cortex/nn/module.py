"""Module system: parameter registration, modes and state dicts."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterator, Tuple

from .._C import Tensor


class Module:
    """Base class for all layers and models.

    Assigning a Tensor creates (or replaces) a parameter. Assigning a Module
    registers a child module. Both are visible to :meth:`parameters` and
    :meth:`state_dict`.
    """

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "training", True)

    # -- registration ----------------------------------------------------
    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, Tensor):
            if value.requires_grad:
                self._parameters[name] = value
            else:
                self._buffers[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        object.__delattr__(self, name)

    def register_parameter(self, name: str, param: Tensor) -> None:
        self._parameters[name] = param
        object.__setattr__(self, name, param)

    def register_module(self, name: str, module: "Module") -> None:
        self._modules[name] = module
        object.__setattr__(self, name, module)

    def register_buffer(self, name: str, tensor: Tensor) -> None:
        """Register non-trainable state that still belongs to the model file."""
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    # -- inspection ------------------------------------------------------
    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Tensor]]:
        for name, param in self._parameters.items():
            yield (f"{prefix}{name}" if not prefix else f"{prefix}.{name}"), param
        for name, child in self._modules.items():
            child_prefix = f"{name}" if not prefix else f"{prefix}.{name}"
            yield from child.named_parameters(child_prefix)

    def parameters(self):
        return [param for _, param in self.named_parameters()]

    def named_buffers(self, prefix: str = "") -> Iterator[Tuple[str, Tensor]]:
        for name, buf in self._buffers.items():
            yield (f"{name}" if not prefix else f"{prefix}.{name}"), buf
        for name, child in self._modules.items():
            child_prefix = f"{name}" if not prefix else f"{prefix}.{name}"
            yield from child.named_buffers(child_prefix)

    def buffers(self):
        return [buf for _, buf in self.named_buffers()]

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "Module"]]:
        yield prefix, self
        for name, child in self._modules.items():
            child_prefix = f"{name}" if not prefix else f"{prefix}.{name}"
            yield from child.named_modules(child_prefix)

    def children(self):
        return list(self._modules.values())

    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def parameter_count(self) -> int:
        return sum(int(p.numel) for p in self.parameters())

    # -- persistence -----------------------------------------------------
    def state_dict(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = OrderedDict()
        for name, param in self.named_parameters():
            out[name] = param.detach().clone()
        for name, buf in self.named_buffers():
            out[name] = buf.detach().clone()
        return out

    def load_state_dict(self, state: Dict[str, Tensor], strict: bool = True) -> None:
        own = dict(self.named_parameters())
        own.update(dict(self.named_buffers()))
        if strict:
            missing = set(own) - set(state)
            unexpected = set(state) - set(own)
            if missing or unexpected:
                raise KeyError(
                    f"state_dict mismatch: missing={sorted(missing)} unexpected={sorted(unexpected)}"
                )
        for name, param in own.items():
            if name not in state:
                continue
            incoming = state[name]
            if list(incoming.shape) != list(param.shape):
                raise ValueError(
                    f"shape mismatch for {name}: expected {list(param.shape)}, got {list(incoming.shape)}"
                )
            param.copy_(incoming)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):  # pragma: no cover - overridden
        raise NotImplementedError(f"{type(self).__name__}.forward is not implemented")

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}("]
        for name, child in self._modules.items():
            text = str(child).replace("\n", "\n  ")
            lines.append(f"  ({name}): {text}")
        lines.append(")")
        return "\n".join(lines)
