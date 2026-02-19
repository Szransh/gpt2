import os
import math
import time
import argparse
import requests
from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

# ============================================================
# DATA PREPARATION
# ============================================================

def download_and_prepare_data():
    data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    bin_path = "tinyshakespeare.bin"
    if not os.path.exists(bin_path):
        print(f"Downloading Tiny Shakespeare...")
        text = requests.get(data_url).text
        enc = tiktoken.get_encoding("gpt2")
        tokens = np.array(enc.encode_ordinary(text), dtype=np.uint16)
        header = np.zeros(256, dtype=np.int32)
        header[0], header[2] = 20240520, len(tokens)
        with open(bin_path, "wb") as f:
            f.write(header.tobytes())
            f.write(tokens.tobytes())
    return bin_path

# ============================================================
# MODEL
# ============================================================

class NewGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head, self.n_embd = config.n_head, config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.res_scale = True
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))
        self.use_flash = config.use_flash

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if self.use_flash:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            y = F.softmax(att, dim=-1) @ v

        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = NewGELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.res_scale = True
    def forward(self, x): return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(config.n_embd), nn.LayerNorm(config.n_embd)
        self.attn, self.mlp = CausalSelfAttention(config), MLP(config)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    use_flash: bool = False

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if hasattr(m, "res_scale"):
                std *= (2 * self.config.n_layer) ** -0.5
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(0, T, device=idx.device))
        for block in self.transformer.h: x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

# ============================================================
# TRAINING LOGIC
# ============================================================

class DataLoader:
    def __init__(self, path, B, T):
        with open(path, "rb") as f:
            header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
            self.tokens = np.frombuffer(f.read(), dtype=np.uint16)
        self.B, self.T, self.pos = B, T, 0
    def next(self):
        buf = torch.tensor(self.tokens[self.pos:self.pos + self.B*self.T + 1].astype(np.int32), dtype=torch.long)
        self.pos += self.B*self.T
        if self.pos + self.B*self.T + 1 >= len(self.tokens): self.pos = 0
        return buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=4, help="Micro-batch size")
    parser.add_argument("--total_batch_size", type=int, default=32768, help="Target tokens per update")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--inference_only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = tiktoken.get_encoding("gpt2")

    if args.inference_only:
        if not os.path.exists("best_model.pt"): return
        checkpoint = torch.load("best_model.pt", map_location=device)
        model = GPT(checkpoint['config']).to(device)
        model.load_state_dict(checkpoint['model'])
        model.eval()
        context = torch.tensor(enc.encode("KING:"), device=device).unsqueeze(0)
        output = model.generate(context, max_new_tokens=100)
        print(f"\n--- INFERENCE ---\n{enc.decode(output[0].cpu().numpy())}\n")
        return

    # Configuration for GPT-2 124M
    bin_path = download_and_prepare_data()
    config = GPTConfig(n_layer=12, n_head=12, n_embd=768, block_size=1024, use_flash=(device=="cuda"))
    model = GPT(config).to(device)
    
    # Gradient Accumulation Logic
    grad_accum_steps = args.total_batch_size // (args.batch_size * config.block_size)
    print(f"Tokens per update: {args.total_batch_size} | Accumulation steps: {grad_accum_steps}")

    ptdtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    ctx = torch.amp.autocast(device_type=device, dtype=ptdtype) if device == "cuda" else nullcontext()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=(device=="cuda"))
    
    loader = DataLoader(bin_path, args.batch_size, config.block_size)
    best_loss = float("inf")

    model.train()
    for step in range(args.iterations):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        
        # Accumulate gradients
        for micro_step in range(grad_accum_steps):
            x, y = loader.next()
            x, y = x.to(device), y.to(device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum_steps # Scale loss
            loss_accum += loss.detach()
            loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        if device == "cuda": torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000

        if loss_accum < best_loss:
            best_loss = loss_accum.item()
            torch.save({'model': model.state_dict(), 'config': config}, "best_model.pt")

        print(f"step {step:4d} | loss {loss_accum.item():.4f} | {dt:.2f}ms")

        if step > 0 and step % 100 == 0:
            model.eval()
            out = model.generate(torch.tensor(enc.encode("KING:"), device=device).unsqueeze(0), 40)
            print(f"\n--- SAMPLE ---\n{enc.decode(out[0].cpu().numpy())}\n")
            model.train()

if __name__ == "__main__":
    main()