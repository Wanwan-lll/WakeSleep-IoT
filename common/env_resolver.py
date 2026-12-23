"""Environment path resolution, config loading, and Transformers 5.5.3 / Qwen3 helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CONFIG_PATH = REPO_ROOT / "configs" / "experiment.yaml"

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    arch = cfg.setdefault("arch", {})
    schema = str(cfg.get("schema_version", "iotj_v1.6"))
    if os.environ.get("WAKESLEEP_MASK_HOP_ROLES", "").strip() in ("1", "true", "True"):
        arch["mask_text_hop_roles"] = True
        if "_norole" not in schema:
            schema = f"{schema}_norole"
    if os.environ.get("WAKESLEEP_SUBTLE_REVERSAL", "").strip() in ("1", "true", "True"):
        arch["subtle_reversal_prompt"] = True
        if "_subtlerev" not in schema:
            schema = f"{schema}_subtlerev"
    cfg["schema_version"] = schema
    return cfg


def load_a_config() -> dict[str, Any]:
    """A full has its own cache, teacher bank and results after the split correction."""
    cfg = load_config()
    cfg["schema_version"] = cfg["schema_version"].replace("iotj_v1.6", "iotj_v1.7a_disjoint", 1)
    return cfg


def get_project_root(cfg: dict[str, Any] | None = None) -> Path:
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        p.mkdir(parents=True, exist_ok=True)
        return p
    slug = (cfg or {}).get("project_slug", "wakesleep")
    p = REPO_ROOT / "local_run_data" / slug
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_cache_root(cfg: dict[str, Any], mode: str) -> Path:
    root = get_project_root(cfg)
    schema = str(cfg.get("schema_version", "iotj_v1.0")).replace(".", "_")
    if mode == "smoke":
        p = root / "smoke_cache" / f"{schema}_smoke"
    else:
        p = root / "cache" / schema / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_datasets_dir(cfg: dict[str, Any], mode: str) -> Path:
    root = get_project_root(cfg)
    schema = str(cfg.get("schema_version", "iotj_v1.0")).replace(".", "_")
    if mode == "smoke":
        p = root / "smoke_cache" / f"datasets_{schema}_smoke"
    else:
        p = root / "datasets" / schema / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_checkpoints_dir(cfg: dict[str, Any]) -> Path:
    p = get_project_root(cfg) / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_valid_model_dir(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    try:
        return any(
            p.name.endswith(".safetensors")
            or p.name.endswith(".bin")
            or p.name == "model.safetensors.index.json"
            for p in path.iterdir()
        )
    except OSError:
        return False


def resolve_model_path(
    key_or_candidates: str | list[str],
    cfg: dict[str, Any] | None = None,
    allow_download: bool = False,
    allow_missing: bool = False,
) -> str:
    """Resolve trusted local model directories, with opt-in downloads only."""
    cfg_obj = cfg if cfg is not None else load_config()
    if isinstance(key_or_candidates, str):
        key = key_or_candidates
        if key == "teacher":
            candidates = list(cfg_obj["teacher"]["candidates"])
        else:
            candidates = list(cfg_obj.get("backbones", {}).get(key, [key]))
    else:
        candidates = list(key_or_candidates)
    project_models_dir = get_project_root(cfg_obj) / "models"
    base = Path(os.environ.get("WAKESLEEP_MODELS") or project_models_dir).expanduser()
    for cand in candidates:
        path = Path(cand).expanduser()
        for probe in (path if path.is_absolute() else base / path.name, project_models_dir / path.name):
            if _is_valid_model_dir(probe):
                return str(probe)

    # Explicit download only.
    if allow_download and candidates:
        from huggingface_hub import snapshot_download

        target_dir = Path(project_models_dir) / Path(candidates[0]).name
        target_dir.mkdir(parents=True, exist_ok=True)
        return snapshot_download(repo_id=candidates[0], local_dir=str(target_dir))

    if allow_missing:
        return f"MISSING:{candidates[0] if candidates else 'unknown'}"

    raise FileNotFoundError(
        f"Unable to resolve local model from candidates={candidates} (allow_download={allow_download})."
    )


def format_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str | None = None,
) -> str:
    """Apply chat template with Qwen3 enable_thinking=False and safe fallback."""
    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def strip_thinking(text: str) -> str:
    cleaned = THINK_CLOSED_RE.sub("", text)
    cleaned = THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def load_hf_model_and_tokenizer(
    model_path: str,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
) -> tuple[Any, Any]:
    """Load BF16 model & left-padded/left-truncated tokenizer compatible with Transformers 5.5.3."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kwargs: dict[str, Any] = {
        "attn_implementation": attn_implementation,
        "low_cpu_mem_usage": True,
        "device_map": {"": device} if torch.cuda.is_available() else None,
        "trust_remote_code": False,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **kwargs)
    if not torch.cuda.is_available():
        model = model.to(device)
    model.eval()
    return model, tok
