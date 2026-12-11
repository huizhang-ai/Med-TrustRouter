"""Construct provider clients with the model settings and environment credentials."""

import os

import yaml

from utils.llm_client import OpenAICompatibleClient
from utils.paths import ROOT

MODEL_CONFIG = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
MODEL_REGISTRY = MODEL_CONFIG["models"]


def client_for(alias, **overrides):
    if alias not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model alias {alias!r}; choose from {sorted(MODEL_REGISTRY)}")
    config = MODEL_REGISTRY[alias]
    api_base = os.environ.get(config["api_base_env"], "").strip() or config["api_base_default"]
    if alias.startswith("deepseek") and api_base.rstrip("/") == "https://api.deepseek.com":
        api_base += "/v1"
    api_key = os.environ.get(config["api_key_env"], "").strip()
    if not api_key:
        raise RuntimeError(f"Set {config['api_key_env']} to use {alias}.")
    settings = {"temperature": MODEL_CONFIG["temperature"], "extra_body": dict(config.get("extra_body", {}))}
    settings.update(overrides)
    return OpenAICompatibleClient(api_base=api_base.rstrip("/"), api_key=api_key,
                                  model=config["model_name"], **settings)
