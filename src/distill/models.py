"""Offline generation and independent, answer-only LoRA fits.

Heavy imports are local so that orchestration never initializes CUDA. Run one
Predictor or training arm per process, then exit before loading another model.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time


SUFFIX = (
    "",
    '\nReturn only one JSON object. Use the key "price" and an unquoted number.',
    '\nStart with {"price": and end with }. No prose or code fences.',
)
RETRY = "\nRespond again in valid JSON only, with one numeric price and no other fields."
WARMUP = 'Return the number 3 in a JSON object with the key "price".'
BATCH = 16
LR = 0.0002


def parse(text):
    """Require the entire response to be one JSON object with one numeric price."""
    class Pairs(list):
        pass

    try:
        pairs = json.loads(text, object_pairs_hook=Pairs)
        if not isinstance(pairs, Pairs) or len(pairs) != 1:
            return None
        key, value = pairs[0]
        if key == "price" and type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        pass
    return None


def answer(price):
    if type(price) not in (int, float) or not math.isfinite(price):
        raise ValueError("Only finite numbers are admissible as targets")
    return '{"price": ' + format(price, ".4f") + "}"


def targets(row, arm):
    if arm == "pure":
        return [(answer(row["teacher"]), 1.0)]
    if arm == "hybrid":
        return [(answer(row["teacher"]), 0.5), (answer(row["reference"]), 0.5)]
    raise ValueError("Unknown training arm")


class _Bytes:
    """Tiny offline tokenizer. IDs 0, 1 and 2 are padding, BOS and EOS."""
    eos_token_id = 2

    @staticmethod
    def encode(text, add_special_tokens=False):
        return [i + 3 for i in text.encode("utf-8")]

    def apply_chat_template(self, messages, **kwargs):
        return [1] + self.encode("User: " + messages[0]["content"] + "\nAssistant: ")

    def decode(self, ids, **kwargs):
        return bytes(int(i) - 3 for i in ids if i >= 3).decode("utf-8", "replace")


def _prefix(tokenizer, prompt, repair=0, retry=False):
    text = prompt + SUFFIX[repair] + (RETRY if retry else "")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, date_string="01 Jan 2025",
    )


def supervised(tokenizer, prompt, target, repair=0):
    prefix = _prefix(tokenizer, prompt, repair)
    final = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    # Microbatch one, with no padding. Never truncate the prompt or the solution.
    return prefix + final, [-100] * len(prefix) + final


def _load(config, role, lora):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if config["smoke"]:
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.set_num_threads(1)
        tokenizer = _Bytes()
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=259, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=4096, pad_token_id=0,
        ))
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Model execution requires an available NVIDIA GPU")
        source = Path(config[role + "_path"])
        if not source.is_dir():
            raise FileNotFoundError("The pinned model directory is missing")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[config["dtype"]]
        tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=True, trust_remote_code=False,
        )
        options = {}
        if role == "teacher" and config["nf4"]:
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, use_safetensors=True,
            trust_remote_code=False, device_map={"": 0}, dtype=dtype, **options,
        )
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise RuntimeError("Unexpected CPU or disk offload")
        if options and not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("NF4 loading failed")
    if tokenizer.eos_token_id is None:
        raise ValueError("The selected template lacks an end token")
    model.requires_grad_(False)
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model

        torch.manual_seed(seed)
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
            lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none",
        ))
    return tokenizer, model


def _hash_tensors(named):
    import torch

    sha = hashlib.sha256()
    for key, param in named.items():
        sha.update(key.encode())
        sha.update(memoryview(param.detach().contiguous().view(torch.uint8).cpu().numpy()))
    return sha.hexdigest()


def _parameters(model):
    adapter, base = {}, {}
    for name, p in model.named_parameters():
        if p.requires_grad != (".lora_" in name):
            raise RuntimeError("Unexpected trainable parameter or frozen adapter")
        (adapter if p.requires_grad else base)[name] = p
    if not adapter or not base:
        raise RuntimeError("Incomplete base or adapter")
    return adapter, base


def _restore(params, weights):
    import torch

    if weights.keys() != params.keys():
        raise RuntimeError("Checkpoint parameter mismatch")
    with torch.no_grad():
        for key, p in params.items():
            if p.shape != weights[key].shape or p.dtype != weights[key].dtype:
                raise RuntimeError("Checkpoint tensor mismatch")
            p.copy_(weights[key])


def _peak(smoke):
    if smoke:
        return 0.0
    import torch
    return torch.cuda.max_memory_allocated() / 2**20


def _generate(model, tokenizer, config, prompt, retry=False):
    import torch
    from transformers import GenerationConfig

    prefix = _prefix(tokenizer, prompt, config.get("repair", 0), retry)
    budget = int(config["max_new_tokens"])
    if len(prefix) + budget > model.config.max_position_embeddings:
        raise ValueError("Complete prompt and generation budget exceed context")
    ids = torch.tensor([prefix], device=model.device)
    eos = tokenizer.eos_token_id
    policy = GenerationConfig(
        max_new_tokens=budget, do_sample=False, num_beams=1, use_cache=True,
        pad_token_id=eos, eos_token_id=model.generation_config.eos_token_id or eos,
    )
    with torch.inference_mode():
        generated = model.generate(
            ids, attention_mask=torch.ones_like(ids), generation_config=policy,
            use_model_defaults=False, do_sample=False, num_beams=1,
        )[0, len(prefix):].tolist()
    if config["smoke"]:
        # Give the report a reproducible numeric fixture, including adapter reloads.
        return answer(sum(generated) / 100), len(generated)
    return tokenizer.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    ), len(generated)


class Predictor:
    """One local model, batch one, including an unmeasured warm-up pass."""

    def __init__(self, config, role, adapter=None):
        if role not in ("teacher", "student") or (role == "teacher" and adapter):
            raise ValueError("Invalid inference role")
        self.config = config
        self.fake = config["smoke"] and role == "teacher"
        if not self.fake:
            import torch

            self.tokenizer, self.model = _load(config, role, adapter is not None)
            if adapter is not None:
                params, base = _parameters(self.model)
                saved = torch.load(Path(adapter) / "adapter.pt", map_location="cpu", weights_only=True)
                if _hash_tensors(base) != saved["base_sha256"]:
                    raise ValueError("Base weights differ from training")
                _restore(params, saved["weights"])
                if _hash_tensors(params) != saved["adapter_sha256"]:
                    raise ValueError("Adapter reload mismatch")
            self.model.requires_grad_(False).eval()
        self.predict(WARMUP)

    def predict(self, prompt, retry=False):
        gpu = not self.config["smoke"]
        if gpu:
            import torch
            torch.cuda.synchronize()
        start = time.perf_counter()
        if self.fake:
            text = answer(int(hashlib.sha256(prompt.encode()).hexdigest()[:4], 16) / 1000)
            count = len(text)
        else:
            text, count = _generate(self.model, self.tokenizer, self.config, prompt, retry)
        if gpu:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return {"text": text, "tokens": count, "seconds": seconds, "peak_mb": _peak(not gpu)}


def _loss(model, tokenizer, prompt, target, repair):
    import torch
    import torch.nn.functional as F

    ids, labels = supervised(tokenizer, prompt, target, repair)
    if len(ids) > model.config.max_position_embeddings:
        raise ValueError("Complete training sequence exceeds context")
    y = [i for i in labels if i != -100]
    # The last prompt token predicts the first answer token. Compute only these
    # logits so that the large vocabulary projection skips all earlier positions.
    logits = model(
        input_ids=torch.tensor([ids[:-1]], device=model.device),
        use_cache=False, logits_to_keep=len(y),
    ).logits[0]
    loss = F.cross_entropy(logits.float(), torch.tensor(y, device=logits.device), reduction="mean")
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Nonfinite sequence loss")
    return loss, len(y)


def _write(path, payload):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _validate(model, tokenizer, config, validation, run, notify):
    model.eval()
    while run["validation_position"] < len(validation):
        row = validation[run["validation_position"]]
        value = parse(_generate(model, tokenizer, config, row["prompt"])[0])
        ref = row["reference"]
        if value is not None:
            run["valid"] += 1
            tolerance = max(0.05, 0.01 * abs(ref))
            run["hits"] += ref - tolerance <= value <= ref + tolerance
        run["validation_position"] += 1
        notify()
    model.train()
    return run["hits"] / len(validation), run["valid"] / len(validation)


def _check_rows(arm, rows, validation):
    if not rows or not validation or arm not in ("pure", "hybrid"):
        raise ValueError("Two nonempty, separate datasets and a known arm are required")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or ids.intersection(row["id"] for row in validation):
        raise ValueError("Training IDs must be distinct and disjoint from validation")
    fields = {"id", "prompt", "teacher"}
    if arm == "hybrid":
        fields.add("reference")
    if any(set(row) != fields for row in rows):
        raise ValueError("Unexpected supervision fields")


def train(config, arm, folder, rows, validation, progress):
    """Train one independent arm. Resume only from the same immutable inputs."""
    import torch

    _check_rows(arm, rows, validation)
    epochs = int(config["epochs"])
    if not 1 <= epochs <= 3:
        raise ValueError("Expected one to three epochs")
    latest, best = Path(folder) / "latest.pt", Path(folder) / "best.pt"
    total = math.ceil(len(rows) / BATCH) * epochs
    gpu = not config["smoke"]
    tokenizer, model = _load(config, "student", True)
    params, base = _parameters(model)
    initial_sha = _hash_tensors(params)
    base_sha = _hash_tensors(base)
    if initial_sha != config.get("initial", initial_sha):
        raise RuntimeError("Fresh adapter does not match locked initialization")
    if gpu and config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu and config["dtype"] == "float16")
    inputs = [arm, initial_sha, base_sha, config["seed"], config.get("repair", 0),
              epochs, BATCH, LR, config["max_new_tokens"], rows, validation]
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    run = dict(epoch=0, position=0, step=0, tokens=0, passes=0, loss=0.0,
               validation_position=0, hits=0, valid=0,
               validation=[], validation_coverage=[], train_loss=[], seconds=0.0,
               peak_mb=0.0, fingerprint=fingerprint)
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        run = checkpoint["run"]
        if run["fingerprint"] != fingerprint:
            raise RuntimeError("Refusing an incompatible training checkpoint")
        _restore(params, checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if gpu:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        del checkpoint
    elapsed = run["seconds"]
    start = time.perf_counter()

    def save(is_best=False):
        run["seconds"] = elapsed + time.perf_counter() - start
        run["peak_mb"] = max(run["peak_mb"], _peak(not gpu))
        payload = dict(
            run=run, weights={k: v.detach().cpu() for k, v in params.items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if gpu else None,
        )
        if is_best:
            _write(best, payload)
        _write(latest, payload)

    def notify():
        try:
            event = dict(step=run["step"], total=total, epoch=run["epoch"],
                         best=max(run["validation"], default=None))
            if run["validation_position"]:
                event["validation_position"] = run["validation_position"]
            progress(event)
        except BaseException:
            save()
            raise

    model.train()
    while run["epoch"] < epochs:
        order = list(range(len(rows)))
        random.Random(config["seed"] + run["epoch"]).shuffle(order)
        while run["position"] < len(rows):
            batch = order[run["position"]:run["position"] + BATCH]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                row = rows[i]
                for target, weight in targets(row, arm):
                    loss, n = _loss(model, tokenizer, row["prompt"], target, config.get("repair", 0))
                    scaler.scale(loss * (weight / len(batch))).backward()
                    run["loss"] += loss.item() * weight
                    run["tokens"] += n
                    run["passes"] += 1
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            if not norm.item():
                raise FloatingPointError("Zero adapter gradient")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run["position"] += len(batch)
            run["step"] += 1
            if run["step"] % 25 == 0:
                save()
            notify()
        score, coverage = _validate(model, tokenizer, config, validation, run, notify)
        improved = score > max(run["validation"], default=-1.0)
        run["validation"].append(score)
        run["validation_coverage"].append(coverage)
        run["train_loss"].append(run["loss"] / len(rows))
        run.update(epoch=run["epoch"] + 1, position=0, loss=0.0,
                   validation_position=0, hits=0, valid=0)
        save(improved)
        notify()

    final_sha = _hash_tensors(params)
    if final_sha == initial_sha or _hash_tensors(base) != base_sha or run["step"] != total:
        raise RuntimeError("Training integrity checks failed")
    model.eval()
    probe = _generate(model, tokenizer, config, validation[0]["prompt"])[0]
    _write(Path(folder) / "final" / "adapter.pt", dict(
        base_sha256=base_sha, adapter_sha256=final_sha,
        weights={k: v.detach().cpu() for k, v in params.items()},
    ))
    return dict(
        steps=run["step"], epochs=epochs, questions=len(rows), passes=run["passes"],
        supervised_tokens=run["tokens"], train_loss=run["train_loss"],
        validation=run["validation"], validation_coverage=run["validation_coverage"],
        seconds=run["seconds"], peak_mb=run["peak_mb"], initial_sha256=initial_sha,
        adapter_sha256=final_sha, base_sha256=base_sha, _probe=probe,
    )
