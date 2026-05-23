# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the GPT-2 model
import os
import inspect
from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch._inductor.config as config
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.optim import ZeroRedundancyOptimizer
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint_sequential
from typing import Tuple

def print0(*args, **kwargs):
    # modified print that only prints from the master process
    # if this is not a distributed run, it's just a print
    if int(os.environ.get("RANK", 0)) == 0:
        print(*args, **kwargs)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=512, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )



def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.
    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """

    q_cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    q_sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * q_cos) + (rotate_half(q) * q_sin)
    if k.shape[-2] != q.shape[-2]:
        k_position_ids = torch.arange(k.shape[-2], device=k.device).unsqueeze(0)
        k_cos = cos[k_position_ids].unsqueeze(unsqueeze_dim)
        k_sin = sin[k_position_ids].unsqueeze(unsqueeze_dim)
        k_embed = (k * k_cos) + (rotate_half(k) * k_sin)
    else:
        k_embed = (k * q_cos) + (rotate_half(k) * q_sin)
    return q_embed, k_embed

class NewGELU(nn.Module):
    """Careful there are a few versions of GeLU, this one is the exact one used by OpenAI"""
    def forward(self, input):
        return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))


class PowerRelu(nn.Module):
    def __init__(self, p=1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.p = p

    def extra_repr(self) -> str:
        return f'The output of ReLU function is raised to the power of {self.p}' 
        
    def forward(self, x):
        out = self.relu(x)
        return torch.pow(out, self.p)


class ReweightPowerRelu(nn.Module):
    """Stable ReLU^p used in the second-stage LSSAR re-weighting."""
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.learning = bool(config.learning)
        if config.layer_scale_p:
            layer_idx = 0 if layer_idx is None else layer_idx
            layer_order = 1.0 + (float(config.order) - 1.0) * layer_idx / max(config.n_layer - 1, 1)
        else:
            layer_order = float(config.order)

        target_val = max(layer_order - 1.0, 1e-4)
        p_raw_init = target_val + torch.log(-torch.expm1(torch.tensor(-target_val))).item()
        if self.learning:
            self.p_raw = nn.Parameter(torch.full((config.n_head,), p_raw_init))
        else:
            self.register_buffer("p_raw", torch.full((config.n_head,), p_raw_init))

    @property
    def p(self):
        return F.softplus(self.p_raw) + 1

    def extra_repr(self) -> str:
        status = "learnable" if self.learning else "fixed"
        return f"p={self.p.mean().item():.4f} ({status})"

    def forward(self, x):
        out = self.relu(x)
        # Row-wise max rescaling is scale-invariant after l1 normalisation and
        # avoids overflow when p is large.
        out = out / out.amax(dim=-1, keepdim=True).detach().clamp(min=1e-8)
        return torch.pow(out, self.p.view(1, -1, 1, 1))



class SigmoidAttention(nn.Module):
    'Implementation Sigmoid Attention from Theory, Analysis, and Best Practices for Sigmoid Self-Attention'
    def __init__(self,config):
        super().__init__()
        self.act=nn.Sigmoid()
        self.b=-math.log(config.block_size)
    
    def forward(self, x):
        return self.act(x+self.b)

class SigmoidAttentionplus(nn.Module):
    'A modified Sigmoid Attention via changing b=-log(n) to b=-log(N) and L1 norm afterward.'
    def __init__(self,config):
        super().__init__()
        self.act=nn.Sigmoid()
        self.b=-torch.arange(1,config.block_size+1).view(1,1,config.block_size,1).log()
    
    def forward(self, x):
        return self.act(x+self.b.to(x.device))

class ReLUAttention(nn.Module):
    'Implementation ReLU Attention from A Study on ReLU and Softmax in Transformer'
    def __init__(self,config):
        super().__init__()
        self.act=nn.ReLU(inplace=True)
        self.alpha=nn.Parameter(torch.ones(1))
        self.scale=torch.arange(1,config.block_size+1).view(1,1,config.block_size,1)**-0.5
    
    def forward(self, x):
        return self.act(x*self.alpha*self.scale.to(x.device))

class ReLUAttention1(nn.Module):
    'Implementation ReLU Attention from Replacing softmax with ReLU in vision transformers.'
    def __init__(self,config):
        super().__init__()
        self.act=nn.ReLU(inplace=True)
        self.n=config.block_size
    
    def forward(self, x):
        return self.act(x)/self.n


class gate(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.N=torch.arange(1,config.block_size+1).view(1,1,config.block_size,1)
        self.O=torch.ones_like(self.N)
        self.O[:,:,:3,:]=0
        self.act=ReweightPowerRelu(config, layer_idx=layer_idx)



    def forward(self, attn):

        
        new_attn=self.act(attn*self.N.to(attn.device)-self.O.to(attn.device))
        new_attn = F.normalize(new_attn,p=1.0,dim=-1).type_as(attn)



        return new_attn






class CausalSelfAttention(nn.Module):

    def __init__(self, config, layer_idx=None):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.LLMC_RESIDUAL_SCALE_FLAG = 1
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.length=config.block_size
        head_dim=config.n_embd//config.n_head
        self.head_dim=head_dim  
        self.scale = head_dim ** -0.5


        self.rotary_emb = RotaryEmbedding(head_dim,config.block_size)
        

        if config.free_attn=='1':
            if config.attn_act=='relu':
                self.act=nn.ReLU(inplace=True)
            elif config.attn_act=='gelu':
                self.act=NewGELU()
            elif config.attn_act=='squarer':
                self.act=PowerRelu(p=2)
            elif config.attn_act=='relu6':
                self.act=nn.ReLU6(inplace=True)
            elif config.attn_act=='softplus':
                self.act=nn.Softplus() 
            elif config.attn_act=='sigmoid':
                self.act=nn.Sigmoid()
            elif config.attn_act=='tanh':
                self.act=nn.Tanh()
            elif config.attn_act=='leaky':
                self.act=nn.LeakyReLU()
            elif config.attn_act=='mish':
                self.act=nn.Mish()
            elif config.attn_act=='squarep':
                self.act=SquarePlus()
            elif config.attn_act=='no':
                self.act=nn.Identity()
            elif config.attn_act=='sigmoidplus':
                self.act=SigmoidAttentionplus(config)
        elif config.free_attn=='2' or config.free_attn=='3':
            self.act=nn.Softplus() 
            self.factor=torch.arange(1,config.block_size+1).view(1,1,config.block_size,1).log()*(torch.ones(1)*head_dim).log()
            if config.free_attn=='3':
                self.gate=gate(config, layer_idx=layer_idx)
        elif config.free_attn=='4':
            self.gate=gate(config, layer_idx=layer_idx)
        elif config.free_attn=='5':
            self.act=SigmoidAttention(config)
        elif config.free_attn=='6':
            self.act=ReLUAttention(config)
        elif config.free_attn=='7':
            self.act=ReLUAttention1(config)
        elif config.free_attn=='8':
            self.act=SigmoidAttentionplus(config)
            self.gate=gate(config, layer_idx=layer_idx)
        


        self.att_type=config.free_attn

        

    def forward(self, x,mask,position_ids):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        cos, sin = self.rotary_emb(v, seq_len=self.length)
        q, k = apply_rotary_pos_emb(q, k, cos, sin,position_ids)

        
        if self.att_type=='0' or self.att_type=='4' :
            att = q @ (k.transpose(-2, -1)*self.scale)
            att = att.masked_fill(mask[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            if self.att_type=='4' :
                att = self.gate(att)
        elif self.att_type=='1':
            att = q @ (k.transpose(-2, -1)*self.scale)
            att = self.act(att)
            att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
            att = F.normalize(att,p=1.0,dim=-1)
        elif self.att_type=='2' or self.att_type=='3' :
            q,k = F.normalize(q,p=2.0,dim=-1),F.normalize(k,p=2.0,dim=-1)
            att = q @ k.transpose(-2, -1)
            att = self.act(att*self.factor.to(x.device))
            att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
            att = F.normalize(att,p=1.0,dim=-1)
            if self.att_type=='3' :
                att = self.gate(att)
        elif self.att_type=='5' or self.att_type=='7' :
            att = q @ (k.transpose(-2, -1)*self.scale)
            att = self.act(att)
            att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
        elif self.att_type=='6':
            att = q @ k.transpose(-2, -1)
            att = self.act(att)
            att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
        elif self.att_type=='8':
            att = q @ (k.transpose(-2, -1)*self.scale)
            att = self.act(att)
            att = att.masked_fill(mask[:,:,:T,:T] == 0, 0)
            att = F.normalize(att,p=1.0,dim=-1)
            att = self.gate(att)
        

        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu    = NewGELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.LLMC_RESIDUAL_SCALE_FLAG = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
        self.block_size=config.block_size


    def forward(self, x, mask=None,position_ids=None):
        x = x + self.attn(self.ln_1(x),mask,position_ids)
        x = x + self.mlp(self.ln_2(x))
        return x

# -----------------------------------------------------------------------------
# The main GPT-2 model

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    free_attn: str = '1'
    attn_act: str = 'gelu'
    order: int = 2
    learning: bool = True
    layer_scale_p: bool = False

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.LLMC_SKIP_INIT = 1 # don't init this one, we will tie weights
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights, use a torch rng object to be very careful
        self.init_rng = torch.Generator()
        self.init_rng.manual_seed(42)
        self.apply(self._init_weights)
        self.mask=torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size)
        self.position_ids=torch.arange(0, config.block_size).unsqueeze(0)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # apply special scaled init to the residual projections, per GPT-2 paper
            std = 0.02 if not hasattr(module, 'LLMC_RESIDUAL_SCALE_FLAG') else 0.02/math.sqrt(2 * self.config.n_layer)
            # we want to skip initializing lm_head, which shares parameters with wte
            # and wte was already initialized down below during the Embedding init
            if not hasattr(module, 'LLMC_SKIP_INIT'):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std, generator=self.init_rng)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02, generator=self.init_rng)

    def forward(self, idx, targets=None, return_logits=True):
        device = idx.device

        # forward the GPT model itself
        x = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)

        for block in self.transformer.h:
            x = block(x,self.mask.to(device),self.position_ids.to(device))
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        # there are performance reasons why not returning logits is prudent, if not needed
        if not return_logits:
            logits = None

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type, zero_stage):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print0(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print0(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        print0(f"using fused AdamW: {use_fused}")
        if zero_stage == 1:
            print0("using ZeroRedundancyOptimizer")
            optimizer = ZeroRedundancyOptimizer(**optim_groups[0], optimizer_class=torch.optim.AdamW,
                                                lr=learning_rate, betas=betas, fused=use_fused)
            optimizer.add_param_group(optim_groups[1])
        else:
            print0("using regular AdamW")
            optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):

            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx)
            # pluck the logits at the final step
            logits = logits[:, -1, :]

            # --- START of correction ---
            # Handle greedy decoding for temperature=0
            if temperature == 0.0:
                # Directly take the token with the highest logit score
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Scale logits by temperature for sampling
                logits = logits / temperature
                # Optionally crop the logits to only the top k options
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                # Apply softmax to convert logits to (normalized) probabilities
                probs = F.softmax(logits, dim=-1)
                # Sample from the distribution
                idx_next = torch.multinomial(probs, num_samples=1)
            # --- END of correction ---

            # Append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
