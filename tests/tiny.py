"""A tiny random language model with a character tokenizer, built locally, for testing
the training mechanics on CPU. It knows nothing; its outputs are noise."""

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from teamshare.train.policy import Policy

CHARS = [chr(i) for i in range(32, 127)] + ["\n"]
TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}<eos>{% endfor %}"
    "{% if add_generation_prompt %}[assistant]{% endif %}"
)


def tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{c: i + 3 for i, c in enumerate(CHARS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("[\\s\\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = TEMPLATE
    return fast


def base_model(seed=0):
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=len(CHARS) + 3, n_positions=1024, n_embd=48, n_layer=2, n_head=2,
                        bos_token_id=1, eos_token_id=1)
    return GPT2LMHeadModel(config)


def tiny_policy(seed=0, adapter_path=None, **kw):
    base = base_model(seed)
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
                                                target_modules=["c_attn"], fan_in_fan_out=True))
    return Policy(model, tokenizer(), "cpu", max_prompt_tokens=kw.pop("max_prompt_tokens", 500), gen_batch=16)
