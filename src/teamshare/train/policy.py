"""A language-model policy with one LoRA adapter, for generation and for the
policy-gradient loss, on a single device.

The same weights serve three roles, selected per call:
  * investigators, with the adapter on (the trained policy);
  * the fixed lead and the reader, with the adapter off (the frozen base model).
Nothing else distinguishes them, so "which weights produced this" is always explicit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class Decision:
    """One generated investigator action, as a training row.

    Loss is taken on `output_ids` only. `prompt_ids` is context: observations, tool
    results, board posts and earlier turns are never trained on."""

    prompt_ids: list[int]
    output_ids: list[int]  # includes the end-of-turn token, so stopping is learned too
    advantage: float = 0.0
    meta: dict = field(default_factory=dict)


class Policy:
    def __init__(self, model, tokenizer, device="cpu", max_prompt_tokens=4096, gen_batch=16):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.max_prompt_tokens, self.gen_batch = max_prompt_tokens, gen_batch
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        self.generated_tokens = 0  # counters for compute accounting, all roles together
        self.prompt_tokens = 0
        self.forward_calls = 0
        # The same counts split by who was generating: investigator, lead, reader, eval.
        self.usage: dict[str, dict[str, int]] = {}

    # ----- construction -----

    @classmethod
    def load(cls, name: str, lora: dict | None = None, adapter_path: str | None = None,
             device: str | None = None, dtype=None, **kw) -> "Policy":
        """Load a base model and either attach a fresh LoRA adapter or load a saved one."""
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if device == "cuda" else torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(name)
        base = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
        if adapter_path:
            model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        else:
            model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **(lora or {})))
        return cls(model, tokenizer, device, **kw)

    # ----- text -----

    def encode(self, messages: list[dict]) -> list[int]:
        """Chat history to token ids, ending where the assistant's turn begins. A history
        longer than the limit keeps its most recent tokens."""
        # enable_thinking is ignored by templates that do not define it; for those that
        # do, actions must come out directly, with no reasoning block before them.
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)[-self.max_prompt_tokens :]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    # ----- generation -----

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], adapter: bool, sample: bool, max_new_tokens: int,
                 temperature: float = 1.0, role: str = "investigator") -> list[list[int]]:
        """Generate one continuation per prompt. Returns output ids, each ending with the
        end-of-turn token if the model produced one."""
        self.model.eval()
        outputs: list[list[int]] = [[] for _ in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for start in range(0, len(order), self.gen_batch):
            chunk = order[start : start + self.gen_batch]
            width = max(len(prompts[i]) for i in chunk)
            ids = torch.full((len(chunk), width), self.pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, i in enumerate(chunk):  # left-pad so every prompt ends at the same column
                ids[row, width - len(prompts[i]) :] = torch.tensor(prompts[i])
                mask[row, width - len(prompts[i]) :] = 1
            kwargs = dict(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                          max_new_tokens=max_new_tokens, pad_token_id=self.pad, eos_token_id=self.eos,
                          do_sample=sample)
            if sample:
                kwargs.update(temperature=temperature, top_p=1.0, top_k=0)
            if adapter:
                result = self.model.generate(**kwargs)
            else:
                with self.model.disable_adapter():
                    result = self.model.generate(**kwargs)
            for row, i in enumerate(chunk):
                new = result[row, width:].tolist()
                if self.eos in new:
                    new = new[: new.index(self.eos) + 1]
                else:
                    new = [t for t in new if t != self.pad]
                outputs[i] = new
                self.generated_tokens += len(new)
                self.prompt_tokens += len(prompts[i])
                use = self.usage.setdefault(role, {"generations": 0, "prompt_tokens": 0, "generated_tokens": 0})
                use["generations"] += 1
                use["prompt_tokens"] += len(prompts[i])
                use["generated_tokens"] += len(new)
            self.forward_calls += 1
        return outputs

    # ----- the loss -----

    def token_logprobs(self, batch: list[Decision]) -> list[torch.Tensor]:
        """Log-probability of each output token of each decision under the current
        adapter, with gradients. Prompt tokens are context only."""
        # Evaluation mode on purpose: no dropout, so the distribution being trained is the
        # same one the actions were sampled from. Gradients still flow.
        self.model.eval()
        width = max(len(d.prompt_ids) + len(d.output_ids) for d in batch)
        ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, d in enumerate(batch):
            seq = d.prompt_ids + d.output_ids
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
        out = []
        for row, d in enumerate(batch):
            start, n = len(d.prompt_ids), len(d.output_ids)
            targets = torch.tensor(d.output_ids, device=self.device)
            # The token at position p is predicted from position p - 1. The softmax is
            # taken on the output positions only: over the whole sequence it is
            # (tokens x vocabulary) floats, which is what ran the first preflight out
            # of memory.
            logp = torch.log_softmax(logits[row, start - 1 : start - 1 + n].float(), dim=-1)
            out.append(logp.gather(1, targets[:, None])[:, 0])
        return out

    def loss(self, batch: list[Decision]) -> torch.Tensor:
        """Policy-gradient loss: minus advantage times the mean log-probability of the
        decision's own tokens, averaged over decisions. Identical for every credit
        method; methods differ only in which decisions they supply and with what
        advantage."""
        terms = [-d.advantage * lp.mean() for d, lp in zip(batch, self.token_logprobs(batch))]
        return torch.stack(terms).mean()

    # ----- adapter bookkeeping -----

    def trainable(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def adapter_fingerprint(self) -> str:
        """A hash of the adapter weights, to show they changed or were reloaded exactly."""
        digest = hashlib.sha256()
        for name, p in sorted(self.model.named_parameters()):
            if "lora_" in name:
                digest.update(name.encode())
                digest.update(p.detach().float().cpu().numpy().tobytes())
        return digest.hexdigest()[:16]

    def save(self, path) -> str:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        return self.adapter_fingerprint()
