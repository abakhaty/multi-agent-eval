"""CPU LoRA over SmolLM2. Cache only the frozen prefix, never labels or attention across prompts."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import save_file, load_file

RANK, SCALE, DEPTH = 16, 2.0, 12
BATCH_SIZE = 24
EPOCHS, LR = 5, 0.0015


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

    @torch.no_grad()
    def prepare(self, examples, vocab, bs=32):
        """Prepare causal states of the frozen prefix. A target can't see its own token."""
        text = [prompt+' '+' '.join(y[:-1]) for prompt,y in examples]
        ids,lens,cols=self.encode(text,vocab)
        k=max(len(y) for p,y in examples)
        positions=torch.zeros((len(examples),k),dtype=torch.long)
        targets=torch.full_like(positions,-100)
        for j,(p,y) in enumerate(examples):
            start=int(lens[j])-len(y)
            positions[j,:len(y)]=torch.arange(start,start+len(y))
            targets[j,:len(y)]=torch.tensor([vocab.index(c) for c in y])
            assert torch.equal(ids[j,start+1:start+len(y)],cols[targets[j,:len(y)-1]])
        features=torch.cat([self.features(block) for block in ids.split(bs)])
        return features,positions,cols,targets

    def predict_batch(self,data,idx):
        frozen, pos, cols, targets=data
        x=self.layers(frozen[idx],self.split,len(self.core.layers))
        x=self.core.norm(x[torch.arange(len(idx))[:,None],pos[idx]])
        return F.linear(x,self.lm.lm_head.weight[cols]), targets[idx]

    @torch.no_grad()
    def evaluate(self,data):
        logits=torch.cat([self.predict_batch(data,i)[0] for i in torch.arange(len(data[0])).split(32)])
        return logits.argmax(-1),data[-1]

    def train(self,data,seed,rows,epochs=EPOCHS,lr=LR,optimizer=None):
        self.enable(True)
        opt = optimizer or torch.optim.AdamW(self.params.values(), lr=lr, weight_decay=0.)
        rng=torch.Generator().manual_seed(seed)
        losses=[]
        for _ in range(epochs):
            total=0
            for i in torch.tensor(rows)[torch.randperm(len(rows),generator=rng)].split(BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                logits, target=self.predict_batch(data,i)
                loss=F.cross_entropy(logits.flatten(0,1),target.flatten())
                loss.backward()
                nn.utils.clip_grad_norm_(self.params.values(), 1.0, error_if_nonfinite=True)
                opt.step()
                total+=loss.item()*len(i)
            losses.append(total/len(rows))
        return losses

    @torch.no_grad()
    def rollout(self, prompts, vocab, k):
        """Decode the model's own free choices for k steps. No answer or valid-move mask."""
        ids,lens,cols=self.encode(prompts,vocab)
        result=[]
        for i in range(k):
            x=self.core(ids,use_cache=False).last_hidden_state[torch.arange(len(ids)),lens-1]
            pred=F.linear(x,self.lm.lm_head.weight[cols]).argmax(-1)
            result.append(pred)
            ids=F.pad(ids,(0,1),value=self.tok.pad_token_id)
            ids[torch.arange(len(ids)),lens]=cols[pred]
            lens=lens+1
        return torch.stack(result,1)

    @torch.no_grad()
    def generate(self, prompts, vocab, k):
        """Autoregressive decoding using the LM's KV cache. Right padding is masked."""
        ids,lens,cols=self.encode(prompts,vocab)
        mask=torch.arange(ids.shape[1])[None,:]<lens[:,None]
        pos=mask.cumsum(1)-1
        cache=None
        result=[]
        for i in range(k):
            out=self.core(ids,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            x=out.last_hidden_state[torch.arange(len(ids)),lens-1] if i==0 else out.last_hidden_state[:,-1]
            pred=F.linear(x,self.lm.lm_head.weight[cols]).argmax(-1)
            result.append(pred)
            ids=cols[pred][:,None]
            pos=(lens+i)[:,None]
            mask=F.pad(mask,(0,1),value=True)
        return torch.stack(result,1)
