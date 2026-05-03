import torch
import torch.nn as nn
import math
import re
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import pandas as pd

# =========================
# CSV → TEXT (FIXED)
# =========================
def csv_to_text(path):
    df = pd.read_csv(path)
    text = ""

    for _, row in df.iterrows():
        desc = str(row.get("description", ""))

        if desc.strip():
            text += desc + "\n"
        else:
            name = str(row.get("title", "Unknown"))
            type_ = str(row.get("type", ""))
            year = str(row.get("appeared", ""))
            open_src = str(row.get("is_open_source", ""))

            text += f"{name} is a {type_} programming language from {year}. Open source: {open_src}.\n"

    return text


# =========================
# TOKENIZER (Real BPE)
# =========================
class BPETokenizer:
    def __init__(self, vocab_size=1000):  # 🔥 increased vocab
        self.vocab_size = vocab_size
        self.stoi = {}
        self.itos = {}
        self.merges = {}

    def get_stats(self, tokens):
        pairs = Counter()
        for token in tokens:
            for i in range(len(token)-1):
                pairs[(token[i], token[i+1])] += 1
        return pairs

    def merge_pair(self, tokens, pair):
        new_tokens = []
        bigram = "".join(pair)
        for token in tokens:
            i = 0
            new_token = []
            while i < len(token):
                if i < len(token)-1 and (token[i], token[i+1]) == pair:
                    new_token.append(bigram)
                    i += 2
                else:
                    new_token.append(token[i])
                    i += 1
            new_tokens.append(new_token)
        return new_tokens

    def train(self, text):
        words = text.split()
        tokens = [list(word) + ["</w>"] for word in words]

        vocab = set()
        for token in tokens:
            vocab.update(token)

        while len(vocab) < self.vocab_size:
            pairs = self.get_stats(tokens)
            if not pairs:
                break

            best = max(pairs, key=pairs.get)
            tokens = self.merge_pair(tokens, best)

            merged = "".join(best)
            self.merges[best] = merged
            vocab.add(merged)

        vocab = sorted(vocab)
        self.stoi = {t:i for i,t in enumerate(vocab)}
        self.itos = {i:t for t,i in self.stoi.items()}

    def encode_word(self, word):
        tokens = list(word) + ["</w>"]

        while True:
            pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
            merge_candidates = [p for p in pairs if p in self.merges]

            if not merge_candidates:
                break

            best = merge_candidates[0]
            i = 0
            new_tokens = []
            while i < len(tokens):
                if i < len(tokens)-1 and (tokens[i], tokens[i+1]) == best:
                    new_tokens.append(self.merges[best])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens

    def encode(self, text):
        words = text.split()
        tokens = []
        for w in words:
            tokens.extend(self.encode_word(w))
        return [self.stoi[t] for t in tokens if t in self.stoi]

    def decode(self, ids):
        tokens = [self.itos[i] for i in ids]
        text = "".join(tokens)
        return text.replace("</w>", " ")


# =========================
# DATASET
# =========================
class TextDataset(Dataset):
    def __init__(self, text, tokenizer, seq_len=64):  # 🔥 increased
        self.tokens = tokenizer.encode(text)
        self.seq_len = seq_len

    def __len__(self):
        return max(1, len(self.tokens) - self.seq_len)

    def __getitem__(self, idx):
        x = self.tokens[idx:idx+self.seq_len]
        y = self.tokens[idx+1:idx+self.seq_len+1]
        return torch.tensor(x), torch.tensor(y)


# =========================
# RMSNorm
# =========================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.scale


# =========================
# RoPE
# =========================
def apply_rope(x):
    B, T, H, D = x.shape
    half = D // 2

    freqs = torch.arange(half, device=x.device) / half
    freqs = 1.0 / (10000 ** freqs)

    t = torch.arange(T, device=x.device)
    angles = torch.outer(t, freqs)

    sin = angles.sin()[None, :, None, :]
    cos = angles.cos()[None, :, None, :]

    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)


# =========================
# GQA Attention
# =========================
class GQA(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, n_kv_heads * self.head_dim)
        self.v = nn.Linear(dim, n_kv_heads * self.head_dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v(x).view(B, T, self.n_kv_heads, self.head_dim)

        q = apply_rope(q)
        k = apply_rope(k)

        k = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=2)
        v = v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=2)

        attn = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.head_dim)

        mask = torch.tril(torch.ones(T, T, device=x.device))
        attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(attn, dim=-1)

        out = torch.einsum("bhts,bshd->bthd", attn, v)
        out = out.reshape(B, T, C)

        return self.o(out)


# =========================
# SwiGLU
# =========================
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(dim, hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.w3(torch.nn.functional.silu(self.w1(x)) * self.w2(x))


# =========================
# Transformer Block
# =========================
class Block(nn.Module):
    def __init__(self, dim=128, n_heads=4, n_kv_heads=2):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GQA(dim, n_heads, n_kv_heads)

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dim*4)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# =========================
# FULL MODEL
# =========================
class MiniLLM(nn.Module):
    def __init__(self, vocab_size, dim=128, layers=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)

        self.blocks = nn.ModuleList([
            Block(dim) for _ in range(layers)
        ])

        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, x):
        x = self.emb(x)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return self.head(x)


# =========================
# TRAINING
# =========================
def train_model(model, loader, epochs=5):
    print("🚀 Training started...")
    print(f"Total batches per epoch: {len(loader)}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    for e in range(epochs):
        total_loss = 0

        print(f"\n🧠 Epoch {e+1}/{epochs} ------------------------")

        for i, (x, y) in enumerate(loader):
            logits = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

            # 🔥 live progress every N steps
            if i % 20 == 0:
                print(f"Epoch {e+1} | Batch {i}/{len(loader)} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"✅ Epoch {e+1} Complete | Avg Loss: {avg_loss:.4f}")

    print("\n🎉 Training finished!")

# =========================
# GENERATION (FIXED)
# =========================
@torch.no_grad()
def generate(model, tokenizer, text, max_new=120, temp=0.7, top_k=30):
    model.eval()
    tokens = tokenizer.encode(text)

    for _ in range(max_new):
        x = torch.tensor([tokens[-64:]])  # 🔥 match training
        logits = model(x)

        logits = logits[:, -1, :] / temp

        topk_vals, topk_idx = torch.topk(logits, top_k)
        probs = torch.softmax(topk_vals, dim=-1)

        next_token = topk_idx[0, torch.multinomial(probs, 1)].item()
        tokens.append(next_token)

        if len(tokens) > 120:  # 🔥 safer stop
            break

    return tokenizer.decode(tokens)


# =========================
# RUN
# =========================
text = csv_to_text("lang.csv")

extra_text = """
Python is widely used for AI and backend development.
C++ is known for performance and system-level programming.
JavaScript powers the web.
Rust focuses on memory safety.
"""

text = text + "\n" + extra_text

tokenizer = BPETokenizer(vocab_size=1000)
tokenizer.train(text)

dataset = TextDataset(text, tokenizer, seq_len=64)
loader = DataLoader(dataset, batch_size=16)

model = MiniLLM(
    vocab_size=len(tokenizer.stoi),
    dim=168,
    layers=4
)

train_model(model, loader, epochs=8)

# 🔥 FIXED PROMPT
prompt = "Programming is"

print(generate(model, tokenizer, prompt))
