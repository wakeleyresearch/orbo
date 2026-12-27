"""QLoRA/LoRA SFT, DPO reliability tuning, and LoRA merge launcher for `roob`.

Supports `--check` using Python stdlib alone (verifies config keys and dataset splits
without requiring PyTorch installed yet). Actual training uses Hugging Face
`transformers`, `peft`, `trl`, `datasets`, `accelerate`, `pyyaml`, and optionally
`bitsandbytes` (CUDA 4-bit QLoRA only).

Device handling (`--device auto|cuda|xpu|cpu`, `--load-in-4bit auto|true|false`):
  - `cuda`: QLoRA (bitsandbytes NF4) when `--load-in-4bit` resolves true (YAML default on CUDA).
  - `xpu`:  Defaults to full-precision BF16 LoRA (`load_in_4bit=False`, explicit
            `device_map={"": "xpu"}`); pass `--load-in-4bit true` to opt into XPU NF4 QLoRA.
  - `cpu`:  Defaults to full-precision BF16 LoRA (`load_in_4bit=False`, `device_map=None`,
            `use_cpu=True`/`no_cuda=True`); pass `--load-in-4bit true` to opt into CPU NF4
            QLoRA (`device_map={"": "cpu"}`) and/or `--optim adamw_bnb_8bit` for memory savings.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOB_DIR = SCRIPT_DIR.parent
REPO_ROOT = ROOB_DIR.parent
DEFAULT_CONFIG = ROOB_DIR / "configs" / "qlora_1.5b.yaml"

_GEN_OPEN_RE = re.compile(r"\{%-?\s*generation\s*-?%\}")
_GEN_CLOSE_RE = re.compile(r"\{%-?\s*endgeneration\s*-?%\}")
_INT_RE = re.compile(r"[+-]?\d+(?:_\d+)*")


def _strip_yaml_comment(raw: str) -> str:
    """Strip inline `#` comments outside single/double quotes."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote == '"':
            escaped = True
            continue
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None:
            if idx == 0 or raw[idx - 1].isspace():
                return raw[:idx].rstrip()
    return raw.rstrip()


def _unquote_yaml_scalar(value: str) -> tuple[str, bool]:
    """Remove a single matching outer quote pair if present; return (text, was_quoted)."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        quote = value[0]
        inner = value[1:-1]
        if quote == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        else:
            inner = inner.replace("''", "'")
        return inner, True
    return value, False


def _parse_yaml_scalar(raw_val: str) -> Any:
    """Parse a YAML scalar without PyYAML (bool, null, signed int, float/sci-notation, str)."""
    text, was_quoted = _unquote_yaml_scalar(raw_val.strip())
    if was_quoted:
        return text
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in {"null", "none", "~"}:
        return None
    if _INT_RE.fullmatch(text):
        return int(text.replace("_", ""))
    try:
        return float(text.replace("_", ""))
    except ValueError:
        return text


def _parse_simple_yaml(path: Path) -> dict[str, Any]:
    """Load YAML config using PyYAML when installed, else a stdlib fallback parser."""
    try:
        import yaml  # type: ignore[import-not-found]

        with path.open(encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected top-level YAML mapping in {path}, got {type(loaded).__name__}.")
        return loaded
    except ImportError:
        pass

    root: dict[str, Any] = {}
    section: dict[str, Any] | None = None
    cur_list: list[Any] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _strip_yaml_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and stripped.endswith(":"):
            key = stripped[:-1].strip()
            section = {}
            root[key] = section
            cur_list = None
            continue
        if stripped.startswith("- ") and cur_list is not None:
            cur_list.append(_parse_yaml_scalar(stripped[2:]))
            continue
        if ":" in stripped and section is not None:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            if not v:
                lst: list[Any] = []
                section[k] = lst
                cur_list = lst
            elif v.startswith("[") and v.endswith("]"):
                cur_list = None
                inner = v[1:-1].strip()
                if not inner:
                    section[k] = []
                else:
                    section[k] = [_parse_yaml_scalar(part) for part in inner.split(",")]
            else:
                cur_list = None
                section[k] = _parse_yaml_scalar(v)
    return root


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _validate_config(cfg: dict[str, Any]) -> list[str]:
    """Validate required sections and critical keys using stdlib only."""
    errs: list[str] = []
    required_keys: dict[str, tuple[str, ...]] = {
        "model": ("base_model",),
        "lora": ("r", "lora_alpha", "target_modules"),
        "sft": ("train_file", "val_file", "output_dir"),
        "dpo": ("pairs_file", "output_dir"),
        "export": ("merged_dir",),
    }
    for section, keys in required_keys.items():
        obj = cfg.get(section)
        if not isinstance(obj, dict):
            errs.append(f"Missing required config section: {section!r}")
            continue
        for key in keys:
            val = obj.get(key)
            if val is None or (isinstance(val, str) and not val.strip()):
                errs.append(f"Missing required key: {section}.{key}")
    target_modules = cfg.get("lora", {}).get("target_modules") if isinstance(cfg.get("lora"), dict) else None
    if target_modules is not None and (
        not isinstance(target_modules, list) or not target_modules or not all(isinstance(m, str) and m.strip() for m in target_modules)
    ):
        errs.append("lora.target_modules must be a non-empty list of strings.")
    return errs


def _check_setup(
    cfg: dict[str, Any],
    *,
    requested_device: str = "auto",
    requested_load_in_4bit: str = "auto",
    requested_optim: str | None = None,
    requested_grad_ckpt: bool | None = None,
    requested_group_by_length: bool | None = None,
    requested_eval_steps: int | None = None,
    requested_dpo_val_file: str | None = None,
) -> int:
    errs = _validate_config(cfg)
    if errs:
        for err in errs:
            print(err, file=sys.stderr)
        return 1
    mcfg = cfg["model"]
    lcfg = cfg["lora"]
    scfg = cfg["sft"]
    dcfg = cfg["dpo"]
    ecfg = cfg["export"]

    sft_train = _resolve_repo_path(str(scfg["train_file"]))
    sft_val = _resolve_repo_path(str(scfg["val_file"]))
    dpo_pairs = _resolve_repo_path(str(dcfg["pairs_file"]))
    dpo_val_raw = requested_dpo_val_file or dcfg.get("val_file")
    dpo_val = _resolve_repo_path(str(dpo_val_raw)) if dpo_val_raw else None
    summary: dict[str, str] = {}
    items: list[tuple[str, Path]] = [("train", sft_train), ("val", sft_val), ("dpo", dpo_pairs)]
    if dpo_val is not None:
        items.append(("dpo_val", dpo_val))
    for label, p in items:
        if p.is_file():
            cnt = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
            summary[label] = f"{cnt} rows ({p})"
        else:
            summary[label] = f"not built yet ({p})"

    print(
        json.dumps(
            {
                "ok": True,
                "requested_device": requested_device,
                "requested_load_in_4bit": requested_load_in_4bit,
                "requested_optim": requested_optim or str(scfg.get("optim", "adamw_torch")),
                "requested_gradient_checkpointing": (
                    bool(requested_grad_ckpt)
                    if requested_grad_ckpt is not None
                    else bool(scfg.get("gradient_checkpointing", False))
                ),
                "requested_group_by_length": (
                    bool(requested_group_by_length)
                    if requested_group_by_length is not None
                    else bool(scfg.get("group_by_length", False))
                ),
                "requested_eval_steps": int(requested_eval_steps if requested_eval_steps is not None else scfg.get("eval_steps", 50)),
                "base_model": mcfg.get("base_model"),
                "torch_dtype": mcfg.get("torch_dtype", "bfloat16"),
                "load_in_4bit": bool(mcfg.get("load_in_4bit", True)),
                "lora_r": lcfg.get("r"),
                "lora_alpha": lcfg.get("lora_alpha"),
                "target_modules": lcfg.get("target_modules"),
                "assistant_only_loss": bool(scfg.get("assistant_only_loss", False)),
                "packing": bool(scfg.get("packing", False)),
                "max_seq_length": scfg.get("max_seq_length", scfg.get("max_length", 2048)),
                "num_train_epochs": scfg.get("num_train_epochs", 3),
                "learning_rate": scfg.get("learning_rate", 1.5e-4),
                "warmup_ratio": scfg.get("warmup_ratio", 0.05),
                "eval_steps": int(requested_eval_steps if requested_eval_steps is not None else scfg.get("eval_steps", 50)),
                "save_steps": scfg.get("save_steps", 100),
                "dpo": {
                    "beta": dcfg.get("beta", 0.1),
                    "num_train_epochs": dcfg.get("num_train_epochs", 1),
                    "learning_rate": dcfg.get("learning_rate", 5e-5),
                    "max_length": dcfg.get("max_length", 2048),
                    "max_prompt_length": dcfg.get("max_prompt_length", 1400),
                    "val_file": str(dpo_val) if dpo_val is not None else None,
                },
                "quant_method": ecfg.get("quant_method"),
                "datasets": summary,
            },
            indent=2,
        )
    )
    return 0


def _import_ml_stack() -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
        import trl  # type: ignore[import-not-found]
        from datasets import load_dataset  # type: ignore[import-not-found]
        from peft import LoraConfig, PeftModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Missing ML training package ({exc}). Install training extras in a dedicated venv:\n"
            "  pip install torch transformers datasets peft trl accelerate pyyaml"
            "  # add bitsandbytes only for CUDA 4-bit QLoRA"
        ) from exc

    bnb_cls: Any = None
    try:
        from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

        bnb_cls = BitsAndBytesConfig
    except ImportError:
        bnb_cls = None

    return {
        "torch": torch,
        "transformers": transformers,
        "trl": trl,
        "load_dataset": load_dataset,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": bnb_cls,
        "SFTConfig": SFTConfig,
        "SFTTrainer": SFTTrainer,
        "DPOConfig": DPOConfig,
        "DPOTrainer": DPOTrainer,
    }


def _major_version(mod: Any) -> int:
    raw = str(getattr(mod, "__version__", "0"))
    head = raw.split(".", 1)[0]
    digits = "".join(ch for ch in head if ch.isdigit())
    return int(digits) if digits else 0


def _resolve_dtype(torch: Any, raw_dtype: str) -> Any:
    dtype_name = str(raw_dtype or "bfloat16")
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise RuntimeError(f"Unsupported torch_dtype {raw_dtype!r}.")
    return dtype


def _require_bnb(ml: dict[str, Any], device: str, reason: str) -> None:
    if ml["BitsAndBytesConfig"] is None:
        raise RuntimeError(
            f"{reason} on {device}, but BitsAndBytesConfig is unavailable. "
            "Install `bitsandbytes` or pass `--load-in-4bit false`."
        )
    try:
        import bitsandbytes  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"{reason} on {device}, but `bitsandbytes` failed to import ({exc})."
        ) from exc
    try:
        from transformers.integrations import (  # type: ignore[import-not-found]
            validate_bnb_backend_availability,
        )

        validate_bnb_backend_availability(raise_exception=True)
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"bitsandbytes backend unavailable for {device}: {exc}") from exc


def _resolve_device_profile(
    ml: dict[str, Any],
    requested: str,
    mcfg: dict[str, Any],
    *,
    load_in_4bit_mode: str = "auto",
) -> dict[str, Any]:
    """Choose execution backend (`cuda`, `xpu`, `cpu`), dtype, quantization, and Trainer flags."""
    torch = ml["torch"]
    cuda_ok = bool(torch.cuda.is_available())
    xpu_mod = getattr(torch, "xpu", None)
    xpu_ok = bool(xpu_mod is not None and xpu_mod.is_available())

    if requested == "auto":
        device = "cuda" if cuda_ok else ("xpu" if xpu_ok else "cpu")
    elif requested == "cuda":
        if not cuda_ok:
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")
        device = "cuda"
    elif requested == "xpu":
        if not xpu_ok:
            raise RuntimeError("Requested --device xpu, but torch.xpu.is_available() is False.")
        device = "xpu"
    elif requested == "cpu":
        device = "cpu"
    else:
        raise RuntimeError(f"Invalid --device {requested!r}.")

    if load_in_4bit_mode not in {"auto", "true", "false"}:
        raise RuntimeError(f"Invalid --load-in-4bit {load_in_4bit_mode!r}.")

    dtype = _resolve_dtype(torch, str(mcfg.get("torch_dtype", "bfloat16")))
    yaml_4bit = bool(mcfg.get("load_in_4bit", True))
    use_4bit = False
    device_map: Any = None
    bf16 = False
    fp16 = False
    use_cpu = False
    pin_memory = False

    if device == "cuda":
        want_cuda_4bit = yaml_4bit if load_in_4bit_mode == "auto" else (load_in_4bit_mode == "true")
        if want_cuda_4bit:
            _require_bnb(ml, device, "4-bit QLoRA requested")
            use_4bit = True
        if dtype == torch.bfloat16 and hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
            print("Warning: CUDA GPU does not report bfloat16 support; falling back to float16.", file=sys.stderr)
            dtype = torch.float16
        device_map = "auto"
        bf16 = dtype == torch.bfloat16
        fp16 = dtype == torch.float16
        pin_memory = True
    elif device == "xpu":
        if load_in_4bit_mode == "true":
            _require_bnb(ml, device, "Opt-in XPU 4-bit QLoRA requested")
            use_4bit = True
            print("Note: Opt-in XPU 4-bit QLoRA enabled via bitsandbytes.", file=sys.stderr)
        elif load_in_4bit_mode == "auto" and yaml_4bit:
            print(
                "Note: Defaulting to full-precision LoRA on XPU (pass --load-in-4bit true to opt into XPU NF4 QLoRA).",
                file=sys.stderr,
            )
        if dtype == torch.bfloat16 and hasattr(xpu_mod, "is_bf16_supported") and not xpu_mod.is_bf16_supported():
            print("Warning: XPU device does not report bfloat16 support; falling back to float16.", file=sys.stderr)
            dtype = torch.float16
        device_map = {"": "xpu"}
        bf16 = dtype == torch.bfloat16
        fp16 = dtype == torch.float16
        pin_memory = False
    else:
        if load_in_4bit_mode == "true":
            _require_bnb(ml, device, "Opt-in CPU 4-bit QLoRA requested")
            use_4bit = True
            print("Note: Opt-in CPU 4-bit QLoRA enabled via bitsandbytes (device_map={'': 'cpu'}).", file=sys.stderr)
        elif load_in_4bit_mode == "auto" and yaml_4bit:
            print(
                "Note: Defaulting to full-precision LoRA on CPU (pass --load-in-4bit true to opt into CPU NF4 QLoRA).",
                file=sys.stderr,
            )
        if dtype == torch.float16:
            print(
                "Warning: float16 AMP training is unreliable on CPU; switching model/compute dtype to float32.",
                file=sys.stderr,
            )
            dtype = torch.float32
        device_map = {"": "cpu"} if use_4bit else None
        use_cpu = True
        bf16 = dtype == torch.bfloat16
        fp16 = False
        pin_memory = False

    profile = {
        "device": device,
        "dtype": dtype,
        "use_4bit": use_4bit,
        "device_map": device_map,
        "bf16": bf16,
        "fp16": fp16,
        "use_cpu": use_cpu,
        "pin_memory": pin_memory,
    }
    print(
        f"[device] backend={device} dtype={dtype} load_in_4bit={use_4bit} "
        f"device_map={device_map!r} bf16={bf16} fp16={fp16}"
    )
    return profile


def _build_bnb_config(ml: dict[str, Any], mcfg: dict[str, Any], profile: dict[str, Any]) -> Any:
    if not profile["use_4bit"]:
        return None
    return ml["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type=str(mcfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(mcfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=profile["dtype"],
    )


def _model_dtype_kwargs(ml: dict[str, Any], dtype: Any) -> dict[str, Any]:
    """Use `dtype=` on transformers >= 5 and `torch_dtype=` on transformers < 5."""
    key = "dtype" if _major_version(ml["transformers"]) >= 5 else "torch_dtype"
    return {key: dtype}


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Keep only kwargs accepted by `fn`'s signature (unless `**kwargs` is present)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs), []
    accepted: dict[str, Any] = {}
    dropped: list[str] = []
    for k, v in kwargs.items():
        if k in params:
            accepted[k] = v
        else:
            dropped.append(k)
    return accepted, dropped


def _apply_common_compat_kwargs(
    cfg_cls: Any,
    ml: dict[str, Any],
    kwargs: dict[str, Any],
    *,
    warmup_ratio: float | None,
    use_cpu: bool,
) -> dict[str, Any]:
    """Map renamed TrainingArguments keys across transformers 4.x / 5.x and TRL releases."""
    params = inspect.signature(cfg_cls).parameters
    out = dict(kwargs)

    # eval_strategy (transformers >= 4.41) vs evaluation_strategy (older)
    if "eval_strategy" in out and "eval_strategy" not in params and "evaluation_strategy" in params:
        out["evaluation_strategy"] = out.pop("eval_strategy")

    # use_cpu (modern) vs no_cuda (legacy)
    if use_cpu:
        if "use_cpu" in params:
            out["use_cpu"] = True
        elif "no_cuda" in params:
            out["no_cuda"] = True

    # warmup_ratio (transformers < 5) vs warmup_steps accepting float in [0, 1) (transformers >= 5)
    if warmup_ratio is not None and "warmup_steps" not in out:
        if _major_version(ml["transformers"]) >= 5 or "warmup_ratio" not in params:
            out["warmup_steps"] = float(warmup_ratio)
        else:
            out["warmup_ratio"] = float(warmup_ratio)

    # group_by_length (transformers < 5) vs train_sampling_strategy="group_by_length" (transformers >= 5)
    if "group_by_length" in out:
        want_gbl = bool(out.pop("group_by_length"))
        if want_gbl:
            if "train_sampling_strategy" in params:
                out["train_sampling_strategy"] = "group_by_length"
            elif "group_by_length" in params:
                out["group_by_length"] = True

    filtered, dropped = _filter_kwargs(cfg_cls, out)
    if dropped:
        print(f"[compat] {cfg_cls.__name__} ignored unsupported args: {dropped}", file=sys.stderr)
    return filtered


def _chat_template_has_generation_tags(tokenizer: Any) -> bool:
    tpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tpl, str) or not tpl.strip():
        return False
    return bool(_GEN_OPEN_RE.search(tpl) and _GEN_CLOSE_RE.search(tpl))


def _tokenize_with_assistant_mask(
    dataset: Any,
    tokenizer: Any,
    *,
    max_seq_length: int,
    split_name: str,
) -> tuple[Any, dict[str, int]]:
    """Pre-tokenize `[system, user, ..., assistant]` rows with `-100` on all prompt tokens.

    Works identically for Qwen2.5, Qwen3, Llama-3.2, and any tokenizer with `chat_template`,
    regardless of whether the Jinja template includes TRL's `{% generation %}` tags.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(
            "Tokenizer has no chat_template, so assistant-only prompt masking cannot safely format messages."
        )

    is_fast = bool(getattr(tokenizer, "is_fast", False))
    skipped_invalid = 0
    skipped_all_masked = 0
    truncated_count = 0
    sample_prompt_tokens = 0
    sample_assistant_tokens = 0
    total_prompt_tokens = 0
    total_assistant_tokens = 0

    def _encode_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        nonlocal skipped_invalid, skipped_all_masked, truncated_count
        nonlocal sample_prompt_tokens, sample_assistant_tokens
        nonlocal total_prompt_tokens, total_assistant_tokens

        out_ids: list[list[int]] = []
        out_mask: list[list[int]] = []
        out_labels: list[list[int]] = []

        for msgs in batch["messages"]:
            if not isinstance(msgs, list) or len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                skipped_invalid += 1
                continue

            prompt_msgs = msgs[:-1]
            full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

            if not full_text.startswith(prompt_text):
                raise RuntimeError(
                    "Chat template rendered full conversation without starting with prompt prefix "
                    f"(split={split_name}); cannot safely mask prompt tokens."
                )

            full_enc = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=is_fast,
            )
            full_ids: list[int] = list(full_enc["input_ids"])
            prompt_ids: list[int] = list(tokenizer(prompt_text, add_special_tokens=False, truncation=False)["input_ids"])

            if len(full_ids) > max_seq_length:
                truncated_count += 1
                full_ids = full_ids[:max_seq_length]

            if full_ids[: len(prompt_ids)] == prompt_ids:
                prompt_len = len(prompt_ids)
            elif is_fast and "offset_mapping" in full_enc:
                # Handle rare BPE merges across the prompt/assistant boundary using character offsets.
                cutoff = len(prompt_text)
                prompt_len = 0
                for idx, (start, end) in enumerate(full_enc["offset_mapping"][: len(full_ids)]):
                    if end <= cutoff:
                        prompt_len = idx + 1
                    else:
                        break
            else:
                prompt_len = min(len(prompt_ids), len(full_ids))

            if prompt_len == 0 or prompt_len >= len(full_ids):
                skipped_all_masked += 1
                continue

            labels = [-100] * prompt_len + full_ids[prompt_len:]
            assistant_tokens = len(full_ids) - prompt_len
            if sample_assistant_tokens == 0:
                sample_prompt_tokens = prompt_len
                sample_assistant_tokens = assistant_tokens
            total_prompt_tokens += prompt_len
            total_assistant_tokens += assistant_tokens

            out_ids.append(full_ids)
            out_mask.append([1] * len(full_ids))
            out_labels.append(labels)

        return {
            "input_ids": out_ids,
            "attention_mask": out_mask,
            "labels": out_labels,
            "length": [len(ids) for ids in out_ids],
        }

    tokenized = dataset.map(
        _encode_batch,
        batched=True,
        remove_columns=list(dataset.column_names),
        desc=f"Tokenizing {split_name} (assistant-only mask)",
    )
    stats = {
        "kept": len(tokenized),
        "truncated": truncated_count,
        "skipped_invalid": skipped_invalid,
        "skipped_all_masked": skipped_all_masked,
        "sample_prompt_tokens": sample_prompt_tokens,
        "sample_assistant_tokens": sample_assistant_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_assistant_tokens": total_assistant_tokens,
    }
    print(f"[sft-mask:{split_name}] {json.dumps(stats)}")
    if len(tokenized) == 0:
        raise RuntimeError(
            f"All examples in split {split_name!r} were empty or fully masked (max_seq_length={max_seq_length})."
        )
    return tokenized, stats


class _AssistantOnlyDataCollator:
    """Dynamic right-padding collator preserving `-100` on prompt and pad labels."""

    def __init__(self, torch_mod: Any, pad_token_id: int) -> None:
        self._torch = torch_mod
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_len)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad_len)
            labels.append(list(f["labels"]) + [-100] * pad_len)
        return {
            "input_ids": self._torch.tensor(input_ids, dtype=self._torch.long),
            "attention_mask": self._torch.tensor(attention_mask, dtype=self._torch.long),
            "labels": self._torch.tensor(labels, dtype=self._torch.long),
        }


def _resolve_resume_arg(output_dir: Path, *, resume: bool, resume_from_checkpoint: str | None) -> Any:
    if resume_from_checkpoint:
        ckpt = Path(resume_from_checkpoint)
        if not ckpt.is_dir():
            raise RuntimeError(f"Checkpoint directory not found: {ckpt}")
        return str(ckpt)
    if resume:
        if output_dir.is_dir() and any(p.is_dir() and p.name.startswith("checkpoint-") for p in output_dir.iterdir()):
            print(f"[resume] Resuming from latest checkpoint in {output_dir}")
            return True
        print(f"[resume] No checkpoint-* found in {output_dir}; starting fresh.")
    return None


def _require_nonempty_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"{label} file not found: {path}")
    if not any(line.strip() for line in path.read_text(encoding="utf-8").splitlines()):
        raise RuntimeError(f"{label} file is empty: {path}")


def _save_and_report_metrics(trainer: Any, output_dir: Path, stage: str, train_result: Any, has_eval: bool) -> None:
    train_metrics = dict(getattr(train_result, "metrics", None) or {})
    if train_metrics:
        trainer.log_metrics(f"{stage}_train", train_metrics)
        trainer.save_metrics(f"{stage}_train", train_metrics)
    eval_metrics: dict[str, Any] = {}
    if has_eval:
        eval_metrics = dict(trainer.evaluate() or {})
        trainer.log_metrics(f"{stage}_eval", eval_metrics)
        trainer.save_metrics(f"{stage}_eval", eval_metrics)
    print(f"[metrics:{stage}] {json.dumps({'train': train_metrics, 'eval': eval_metrics})}")
    trainer.save_state()


def _load_causal_lm(
    ml: dict[str, Any],
    base_model: str,
    profile: dict[str, Any],
    bnb: Any,
    *,
    use_cache: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        **_model_dtype_kwargs(ml, profile["dtype"]),
        "device_map": profile["device_map"],
    }
    # transformers >= 5 enables Hub kernels by default; on Intel Arc XPU the prebuilt
    # `kernels-community/rotary` SYCL kernel can fail to build for this iGPU.
    if _major_version(ml["transformers"]) >= 5 and profile["device"] in {"xpu", "cpu"}:
        kwargs["use_kernels"] = False
    if bnb is not None:
        kwargs["quantization_config"] = bnb
    if not use_cache:
        kwargs["use_cache"] = False
    return ml["AutoModelForCausalLM"].from_pretrained(base_model, **kwargs)


def run_sft(
    cfg: dict[str, Any],
    *,
    device: str = "auto",
    load_in_4bit: str = "auto",
    optim: str | None = None,
    gradient_checkpointing: bool | None = None,
    group_by_length: bool | None = None,
    eval_steps: int | None = None,
    max_steps: int | None = None,
    epochs: float | None = None,
    resume: bool = False,
    resume_from_checkpoint: str | None = None,
) -> None:
    errs = _validate_config(cfg)
    if errs:
        raise RuntimeError("; ".join(errs))

    mcfg = cfg["model"]
    lcfg = cfg["lora"]
    scfg = cfg["sft"]
    train_path = _resolve_repo_path(str(scfg["train_file"]))
    val_path = _resolve_repo_path(str(scfg["val_file"]))
    _require_nonempty_file(train_path, "SFT train")
    _require_nonempty_file(val_path, "SFT val")

    ml = _import_ml_stack()
    torch = ml["torch"]
    profile = _resolve_device_profile(ml, device, mcfg, load_in_4bit_mode=load_in_4bit)
    bnb = _build_bnb_config(ml, mcfg, profile)

    base_model = str(mcfg["base_model"])
    output_dir = _resolve_repo_path(str(scfg["output_dir"]))
    max_seq_length = int(scfg.get("max_seq_length", scfg.get("max_length", 2048)))
    want_assistant_only = bool(scfg.get("assistant_only_loss", False))
    want_packing = bool(scfg.get("packing", False))
    grad_ckpt = (
        bool(gradient_checkpointing)
        if gradient_checkpointing is not None
        else bool(scfg.get("gradient_checkpointing", False))
    )
    want_group_by_length = (
        bool(group_by_length) if group_by_length is not None else bool(scfg.get("group_by_length", False))
    )
    eff_eval_steps = int(eval_steps if eval_steps is not None else scfg.get("eval_steps", 50))
    optim_name = optim or str(scfg.get("optim", "adamw_torch"))

    tokenizer = ml["AutoTokenizer"].from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = _load_causal_lm(ml, base_model, profile, bnb, use_cache=not grad_ckpt)
    if grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = ml["LoraConfig"](
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["lora_alpha"]),
        lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
        bias=str(lcfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lcfg["target_modules"]),
    )

    ds = ml["load_dataset"](
        "json",
        data_files={"train": str(train_path), "validation": str(val_path)},
    )

    sft_sig_params = inspect.signature(ml["SFTConfig"]).parameters
    has_native_aol = "assistant_only_loss" in sft_sig_params
    has_gen_tags = _chat_template_has_generation_tags(tokenizer)

    use_native_aol = False
    use_explicit_mask = False
    data_collator: Any = None
    train_ds = ds["train"]
    eval_ds = ds["validation"]
    if want_assistant_only:
        if has_native_aol and has_gen_tags and not want_packing:
            use_native_aol = True
            print("[sft-mask] Using TRL native assistant_only_loss=True (chat template has {% generation %} tags).")
        else:
            use_explicit_mask = True
            reason = (
                "packing enabled"
                if want_packing
                else ("chat template lacks {% generation %} tags" if not has_gen_tags else "TRL lacks assistant_only_loss")
            )
            print(f"[sft-mask] Using explicit -100 prompt masking ({reason}).")
            train_ds, _ = _tokenize_with_assistant_mask(
                train_ds, tokenizer, max_seq_length=max_seq_length, split_name="train"
            )
            eval_ds, _ = _tokenize_with_assistant_mask(
                eval_ds, tokenizer, max_seq_length=max_seq_length, split_name="validation"
            )
            data_collator = _AssistantOnlyDataCollator(torch, tokenizer.pad_token_id)

    raw_sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(epochs if epochs is not None else scfg.get("num_train_epochs", 3)),
        "per_device_train_batch_size": int(scfg.get("per_device_train_batch_size", 4)),
        "per_device_eval_batch_size": int(scfg.get("per_device_eval_batch_size", scfg.get("per_device_train_batch_size", 4))),
        "gradient_accumulation_steps": int(scfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(scfg.get("learning_rate", 1.5e-4)),
        "lr_scheduler_type": str(scfg.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(scfg.get("weight_decay", 0.01)),
        "logging_steps": int(scfg.get("logging_steps", 10)),
        "eval_strategy": "steps",
        "eval_steps": eff_eval_steps,
        "save_steps": int(scfg.get("save_steps", 100)),
        "save_total_limit": int(scfg.get("save_total_limit", 2)),
        "bf16": profile["bf16"],
        "fp16": profile["fp16"],
        "dataloader_pin_memory": profile["pin_memory"],
        "optim": optim_name,
        "report_to": str(scfg.get("report_to", "none")),
        "seed": int(scfg.get("seed", 42)),
        "packing": False if use_explicit_mask else want_packing,
        "group_by_length": want_group_by_length and (use_explicit_mask or not want_packing),
    }
    if max_steps is not None:
        raw_sft_kwargs["max_steps"] = int(max_steps)
    # Explicitly pass False too: trl >= 1.20 defaults gradient_checkpointing=None -> True.
    raw_sft_kwargs["gradient_checkpointing"] = grad_ckpt
    if grad_ckpt:
        raw_sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "max_length" in sft_sig_params:
        raw_sft_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_sig_params:
        raw_sft_kwargs["max_seq_length"] = max_seq_length
    if use_native_aol:
        raw_sft_kwargs["assistant_only_loss"] = True
    elif has_native_aol:
        raw_sft_kwargs["assistant_only_loss"] = False
    if use_explicit_mask:
        raw_sft_kwargs["remove_unused_columns"] = False

    sft_kwargs = _apply_common_compat_kwargs(
        ml["SFTConfig"],
        ml,
        raw_sft_kwargs,
        warmup_ratio=float(scfg.get("warmup_ratio", 0.05)),
        use_cpu=profile["use_cpu"],
    )
    sft_args = ml["SFTConfig"](**sft_kwargs)

    trainer_sig = inspect.signature(ml["SFTTrainer"]).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "peft_config": lora_cfg,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if data_collator is not None:
        trainer_kwargs["data_collator"] = data_collator

    trainer = ml["SFTTrainer"](**trainer_kwargs)
    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    resume_arg = _resolve_resume_arg(output_dir, resume=resume, resume_from_checkpoint=resume_from_checkpoint)
    train_result = trainer.train(resume_from_checkpoint=resume_arg) if resume_arg is not None else trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    _save_and_report_metrics(trainer, output_dir, "sft", train_result, has_eval=True)


def run_dpo(
    cfg: dict[str, Any],
    *,
    device: str = "auto",
    load_in_4bit: str = "auto",
    optim: str | None = None,
    gradient_checkpointing: bool | None = None,
    group_by_length: bool | None = None,
    eval_steps: int | None = None,
    dpo_val_file: str | None = None,
    adapter_dir: str | None = None,
    max_steps: int | None = None,
    epochs: float | None = None,
    resume: bool = False,
    resume_from_checkpoint: str | None = None,
) -> None:
    errs = _validate_config(cfg)
    if errs:
        raise RuntimeError("; ".join(errs))

    mcfg = cfg["model"]
    scfg = cfg["sft"]
    dcfg = cfg["dpo"]
    pairs_path = _resolve_repo_path(str(dcfg["pairs_file"]))
    _require_nonempty_file(pairs_path, "DPO pairs")

    sft_dir = Path(adapter_dir) if adapter_dir else _resolve_repo_path(str(scfg["output_dir"]))
    if not (sft_dir / "adapter_config.json").is_file():
        raise RuntimeError(f"SFT LoRA adapter not found (missing adapter_config.json): {sft_dir}")

    ml = _import_ml_stack()
    profile = _resolve_device_profile(ml, device, mcfg, load_in_4bit_mode=load_in_4bit)
    bnb = _build_bnb_config(ml, mcfg, profile)

    output_dir = _resolve_repo_path(str(dcfg["output_dir"]))
    grad_ckpt = (
        bool(gradient_checkpointing)
        if gradient_checkpointing is not None
        else bool(dcfg.get("gradient_checkpointing", scfg.get("gradient_checkpointing", False)))
    )
    want_group_by_length = (
        bool(group_by_length)
        if group_by_length is not None
        else bool(dcfg.get("group_by_length", scfg.get("group_by_length", False)))
    )
    optim_name = optim or str(dcfg.get("optim", scfg.get("optim", "adamw_torch")))

    tokenizer = ml["AutoTokenizer"].from_pretrained(str(sft_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = _load_causal_lm(ml, str(mcfg["base_model"]), profile, bnb, use_cache=not grad_ckpt)
    model = ml["PeftModel"].from_pretrained(base, str(sft_dir), is_trainable=True)
    if grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    data_files: dict[str, str] = {"train": str(pairs_path)}
    has_eval = False
    val_raw = dpo_val_file or dcfg.get("val_file")
    if val_raw:
        dpo_val_path = _resolve_repo_path(str(val_raw))
        _require_nonempty_file(dpo_val_path, "DPO val")
        data_files["validation"] = str(dpo_val_path)
        has_eval = True
    ds = ml["load_dataset"]("json", data_files=data_files)

    max_length = int(dcfg.get("max_length", 2048))
    max_prompt_length = int(dcfg.get("max_prompt_length", 1400))
    dpo_sig_params = inspect.signature(ml["DPOConfig"]).parameters
    trainer_sig_params = inspect.signature(ml["DPOTrainer"]).parameters

    if want_group_by_length:
        print(
            "[dpo] Note: ignoring --group-by-length for DPOTrainer (uses prompt_ids/chosen_ids/rejected_ids "
            "without an 'input_ids' column; dynamic per-batch padding is still active).",
            file=sys.stderr,
        )
    raw_dpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "beta": float(dcfg.get("beta", 0.1)),
        "num_train_epochs": float(epochs if epochs is not None else dcfg.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(dcfg.get("per_device_train_batch_size", 2)),
        "gradient_accumulation_steps": int(dcfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(dcfg.get("learning_rate", 5e-5)),
        "lr_scheduler_type": str(dcfg.get("lr_scheduler_type", scfg.get("lr_scheduler_type", "cosine"))),
        "weight_decay": float(dcfg.get("weight_decay", 0.0)),
        "logging_steps": int(dcfg.get("logging_steps", scfg.get("logging_steps", 10))),
        "eval_strategy": "steps" if has_eval else "no",
        "save_steps": int(dcfg.get("save_steps", scfg.get("save_steps", 100))),
        "save_total_limit": int(dcfg.get("save_total_limit", 2)),
        "bf16": profile["bf16"],
        "fp16": profile["fp16"],
        "dataloader_pin_memory": profile["pin_memory"],
        "optim": optim_name,
        "report_to": str(dcfg.get("report_to", scfg.get("report_to", "none"))),
        "seed": int(dcfg.get("seed", scfg.get("seed", 42))),
        "group_by_length": False,
    }
    if has_eval:
        raw_dpo_kwargs["eval_steps"] = int(eval_steps if eval_steps is not None else dcfg.get("eval_steps", scfg.get("eval_steps", 50)))
    if max_steps is not None:
        raw_dpo_kwargs["max_steps"] = int(max_steps)
    raw_dpo_kwargs["gradient_checkpointing"] = grad_ckpt
    if grad_ckpt:
        raw_dpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "max_length" in dpo_sig_params:
        raw_dpo_kwargs["max_length"] = max_length
    if "max_prompt_length" in dpo_sig_params:
        raw_dpo_kwargs["max_prompt_length"] = max_prompt_length

    dpo_warmup = dcfg.get("warmup_ratio", 0.05)
    dpo_kwargs = _apply_common_compat_kwargs(
        ml["DPOConfig"],
        ml,
        raw_dpo_kwargs,
        warmup_ratio=float(dpo_warmup) if dpo_warmup is not None else None,
        use_cpu=profile["use_cpu"],
    )
    dpo_args = ml["DPOConfig"](**dpo_kwargs)

    # ref_model=None reuses the disabled LoRA base weights in memory (no duplicate model load).
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": ds["train"],
    }
    if has_eval:
        trainer_kwargs["eval_dataset"] = ds["validation"]
    if "processing_class" in trainer_sig_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if "max_length" not in dpo_sig_params and "max_length" in trainer_sig_params:
        trainer_kwargs["max_length"] = max_length
    if "max_prompt_length" not in dpo_sig_params and "max_prompt_length" in trainer_sig_params:
        trainer_kwargs["max_prompt_length"] = max_prompt_length

    trainer = ml["DPOTrainer"](**trainer_kwargs)
    resume_arg = _resolve_resume_arg(output_dir, resume=resume, resume_from_checkpoint=resume_from_checkpoint)
    train_result = trainer.train(resume_from_checkpoint=resume_arg) if resume_arg is not None else trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    _save_and_report_metrics(trainer, output_dir, "dpo", train_result, has_eval=has_eval)


def run_merge(cfg: dict[str, Any], *, adapter_dir: str | None = None) -> None:
    errs = _validate_config(cfg)
    if errs:
        raise RuntimeError("; ".join(errs))

    mcfg = cfg["model"]
    ecfg = cfg["export"]
    dpo_path = _resolve_repo_path(str(cfg["dpo"]["output_dir"]))
    sft_path = _resolve_repo_path(str(cfg["sft"]["output_dir"]))
    if adapter_dir:
        src_adapter = Path(adapter_dir)
    elif (dpo_path / "adapter_config.json").is_file():
        src_adapter = dpo_path
    else:
        src_adapter = sft_path
    if not (src_adapter / "adapter_config.json").is_file():
        raise RuntimeError(f"Adapter directory missing adapter_config.json: {src_adapter}")

    ml = _import_ml_stack()
    torch = ml["torch"]
    out_dir = _resolve_repo_path(str(ecfg["merged_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = _resolve_dtype(torch, str(mcfg.get("torch_dtype", "float16")))
    if dtype not in (torch.float16, torch.bfloat16):
        print(
            f"Warning: Merging in {dtype}; float16 or bfloat16 is recommended for convert_hf_to_gguf.py.",
            file=sys.stderr,
        )

    tok_src = str(src_adapter) if (src_adapter / "tokenizer_config.json").is_file() else str(mcfg["base_model"])
    tokenizer = ml["AutoTokenizer"].from_pretrained(tok_src)

    # Always merge cleanly on CPU without bitsandbytes quantization for clean GGUF conversion.
    base = ml["AutoModelForCausalLM"].from_pretrained(
        str(mcfg["base_model"]),
        **_model_dtype_kwargs(ml, dtype),
        device_map=None,
        low_cpu_mem_usage=True,
    )
    merged = ml["PeftModel"].from_pretrained(base, str(src_adapter)).merge_and_unload()
    if hasattr(merged, "config"):
        merged.config.use_cache = True
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    print(f"Merged full weights ({dtype}) from {src_adapter} -> {out_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and merge QLoRA/LoRA/DPO adapters for `roob`.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML config")
    parser.add_argument("--check", action="store_true", help="Validate config and dataset files without running torch")
    parser.add_argument("--stage", choices=("sft", "dpo", "all"), default="sft", help="Training stage")
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "cpu"), default="auto", help="Execution backend")
    parser.add_argument(
        "--load-in-4bit",
        choices=("auto", "true", "false"),
        default="auto",
        help="Quantization mode: auto uses 4-bit on CUDA and BF16 LoRA on XPU/CPU; true/false force opt-in/out",
    )
    parser.add_argument(
        "--optim",
        default=None,
        help="Override optimizer name (e.g. adamw_torch, adamw_bnb_8bit, paged_adamw_8bit)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable gradient checkpointing (memory savings vs compute)",
    )
    parser.add_argument(
        "--group-by-length",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Group similarly sized sequences per batch to cut right-padding waste",
    )
    parser.add_argument("--eval-steps", type=int, default=None, help="Override eval_steps for SFT/DPO")
    parser.add_argument("--dpo-val-file", default=None, help="Optional held-out DPO validation JSONL (overrides dpo.val_file)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps (useful for smoke tests)")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint-* inside output_dir if present")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Explicit checkpoint directory to resume from")
    parser.add_argument("--merge", action="store_true", help="Merge LoRA adapter into full FP16/BF16 weights for GGUF export")
    parser.add_argument("--adapter-dir", help="Explicit adapter directory for --merge or DPO starting adapter")
    args = parser.parse_args(argv)

    try:
        cfg = _parse_simple_yaml(args.config)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.check:
        return _check_setup(
            cfg,
            requested_device=args.device,
            requested_load_in_4bit=args.load_in_4bit,
            requested_optim=args.optim,
            requested_grad_ckpt=args.gradient_checkpointing,
            requested_group_by_length=args.group_by_length,
            requested_eval_steps=args.eval_steps,
            requested_dpo_val_file=args.dpo_val_file,
        )

    try:
        if args.merge:
            run_merge(cfg, adapter_dir=args.adapter_dir)
            return 0
        if args.stage in {"sft", "all"}:
            run_sft(
                cfg,
                device=args.device,
                load_in_4bit=args.load_in_4bit,
                optim=args.optim,
                gradient_checkpointing=args.gradient_checkpointing,
                group_by_length=args.group_by_length,
                eval_steps=args.eval_steps,
                max_steps=args.max_steps,
                epochs=args.epochs,
                resume=args.resume,
                resume_from_checkpoint=args.resume_from_checkpoint,
            )
        if args.stage in {"dpo", "all"}:
            run_dpo(
                cfg,
                device=args.device,
                load_in_4bit=args.load_in_4bit,
                optim=args.optim,
                gradient_checkpointing=args.gradient_checkpointing,
                group_by_length=args.group_by_length,
                eval_steps=args.eval_steps,
                dpo_val_file=args.dpo_val_file,
                adapter_dir=args.adapter_dir if args.stage == "dpo" else None,
                max_steps=args.max_steps,
                epochs=args.epochs,
                resume=args.resume,
                resume_from_checkpoint=args.resume_from_checkpoint if args.stage == "dpo" else None,
            )
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
