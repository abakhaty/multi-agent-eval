"""CPU LoRA over SmolLM2. Cache only the frozen prefix, never labels or attention across prompts."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import save_file, load_file
from corpus import CITIES

RANK, SCALE, DEPTH = 8, 2.0, 10
BATCH_SIZE = 16
EPOCHS, LR = 8, 0.0015


class LoRA(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.a = nn.Parameter(torch.empty(RANK, original.in_features))
        self.b = nn.Parameter(torch.zeros(original.out_features, RANK))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.original(x)
        if self.enabled:
            y = y + SCALE * F.linear(F.linear(x, self.a), self.b)
        return y


class Experiment:
    def __init__(self, path, seed):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                  use_safetensors=True, dtype=torch.float32, attn_implementation='sdpa').eval()
        self.lm.requires_grad_(False)
        self.core = self.lm.model
        self.split = len(self.core.layers) - DEPTH
        torch.manual_seed(seed)
        self.adapt = []
        for layer in self.core.layers[self.split:]:
            for name in ('q_proj', 'v_proj'):
                block = LoRA(getattr(layer.self_attn, name))
                setattr(layer.self_attn, name, block)
                self.adapt.append(block)
        self.params = {k:v for k,v in self.core.named_parameters() if v.requires_grad}

    def enable(self, flag):
        for block in self.adapt:
            block.enabled = flag

    def save(self, path):
        save_file({k:v.detach().contiguous() for k,v in self.params.items()}, str(path))

    def restore(self, path):
        weights = load_file(str(path), device='cpu')
        if weights.keys() != self.params.keys():
            raise ValueError("Mismatched adapter")
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(weights[k])

    def encode(self, texts, choices):
        # Right padding cannot affect any earlier position under causal attention.
        batch = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        lens = batch.attention_mask.sum(1)
        columns = [self.tok.encode(' '+x, add_special_tokens=False) for x in choices]
        if not all(len(c) == 1 for c in columns) or len({c[0] for c in columns}) != len(choices):
            raise ValueError("Choices must have distinct single-token suffixes")
        if any(s[-1].isspace() for s in texts):
            raise ValueError("Unexpected space before completion")
        return batch.input_ids, lens, torch.tensor([c[0] for c in columns])

    def layers(self, x, start, stop):
        pos = torch.arange(x.size(1)).unsqueeze(0)
        rot = self.core.rotary_emb(x, pos)
        for i in range(start, stop):
            x = self.core.layers[i](x, position_ids=pos, position_embeddings=rot,
                                     use_cache=False, attention_mask=None)
        return x

    def features(self, ids):
        return self.layers(self.core.embed_tokens(ids), 0, self.split)

    def scores(self, features, lengths, columns):
        x = self.layers(features, self.split, len(self.core.layers))
        x = self.core.norm(x[torch.arange(len(x)), lengths-1])
        # Exactly the LM's logits for the allowed actions. No learned classification head.
        return F.linear(x, self.lm.lm_head.weight[columns])

    def fit(self, rows, seed):
        self.enable(True)
        opt = torch.optim.AdamW(self.params.values(), lr=LR, weight_decay=0.0)
        ids, lengths, cols = self.encode([p for p,_ in rows], CITIES)
        with torch.no_grad():
            frozen = torch.cat([self.features(b) for b in ids.split(32)])
        targets = torch.tensor([CITIES.index(v) for _,v in rows])
        rng = torch.Generator().manual_seed(seed)
        losses = []
        for _ in range(EPOCHS):
            total = 0.
            for idx in torch.randperm(len(rows), generator=rng).split(BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                logits = self.scores(frozen[idx], lengths[idx], cols)
                loss = F.cross_entropy(logits, targets[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=True)
                opt.step()
                total += loss.item()*len(idx)
            losses.append(total/len(rows))
        with torch.no_grad():
            pred = self.scores(frozen, lengths, cols).argmax(-1)
        return dict(loss=losses, train_acc=(pred==targets).float().mean().item(),
                    tokens=int(lengths.sum())*EPOCHS, trainable=sum(t.numel() for t in self.params.values()))

    @torch.no_grad()
    def predict(self, texts, choices):
        ids, lengths, cols = self.encode(texts, choices)
        scores = self.scores(self.features(ids), lengths, cols)
        return scores.softmax(-1).tolist(), lengths.tolist()
