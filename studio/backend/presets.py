"""Task presets for CORTEX Studio.

Every preset trains a real model through the CORTEX engine. Defaults are sized
for a 16 GB CPU laptop; the config panel can change them.
"""

from __future__ import annotations

from typing import Any, Dict

PRESETS: Dict[str, Dict[str, Any]] = {
    "xor": {
        "id": "xor",
        "name": "XOR classifier",
        "description": "Four samples, one hidden layer. The smallest useful autograd test.",
        "dataset": "synthetic (4 samples)",
        "defaults": {
            "steps": 1200,
            "lr": 0.05,
            "batch": 4,
            "hidden": 8,
            "layers": 1,
            "activation": "tanh",
            "optimizer": "adam",
        },
        "limits": {"steps": [100, 5000], "hidden": [4, 64], "layers": [1, 3]},
    },
    "digits-mlp": {
        "id": "digits-mlp",
        "name": "Handwritten digits (MLP)",
        "description": "784-128-10 perceptron on an MNIST subset, trained batch by batch.",
        "dataset": "MNIST subset",
        "defaults": {
            "steps": 600,
            "lr": 0.001,
            "batch": 64,
            "hidden": 128,
            "layers": 1,
            "activation": "relu",
            "optimizer": "adam",
        },
        "limits": {"steps": [50, 4000], "hidden": [16, 512], "layers": [1, 3]},
    },
    "digits-cnn": {
        "id": "digits-cnn",
        "name": "Convolutional digits",
        "description": "Two convolution stages and a dense head; shows feature maps live.",
        "dataset": "MNIST subset",
        "defaults": {
            "steps": 400,
            "lr": 0.002,
            "batch": 32,
            "hidden": 16,
            "layers": 2,
            "activation": "relu",
            "optimizer": "adam",
        },
        "limits": {"steps": [50, 2000], "hidden": [4, 32], "layers": [1, 3]},
    },
    "char-gpt": {
        "id": "char-gpt",
        "name": "Character transformer",
        "description": "A miniature GPT trained on Tiny Shakespeare with the native attention block.",
        "dataset": "Tiny Shakespeare",
        "defaults": {
            "steps": 400,
            "lr": 0.003,
            "batch": 16,
            "hidden": 64,
            "layers": 1,
            "heads": 4,
            "block": 32,
            "activation": "gelu",
            "optimizer": "adamw",
        },
        "limits": {"steps": [50, 3000], "hidden": [32, 160], "layers": [1, 3], "heads": [2, 8]},
    },
}


def preset_list() -> list[dict]:
    return [
        {
            "id": preset["id"],
            "name": preset["name"],
            "description": preset["description"],
            "dataset": preset["dataset"],
            "defaults": preset["defaults"],
            "limits": preset["limits"],
        }
        for preset in PRESETS.values()
    ]


def merged_config(preset_id: str, overrides: Dict[str, Any] | None) -> Dict[str, Any]:
    if preset_id not in PRESETS:
        raise KeyError(f"unknown preset {preset_id!r}")
    config = dict(PRESETS[preset_id]["defaults"])
    for key, value in (overrides or {}).items():
        if key in config or key in {"seed", "name"}:
            config[key] = value
    config["preset"] = preset_id
    config.setdefault("seed", 7)
    return config
