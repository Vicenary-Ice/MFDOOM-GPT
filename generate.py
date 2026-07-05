import torch
import torch.nn as nn
from torch.nn import functional as F
import json
import re

banned_words = ["fuck", "shit", "bitch", "cunt", "ass", "pussy", "dick", "cock", "cum", "fag", "faggot", "faggotty", "nigga", "Nigga"]

# --- Hyperparameters (must match training) ---
block_size = 256
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.0

device = 'cuda' if torch.cuda.is_available() else 'cpu'

with open("vocab.json", "r") as f:
    vocab = json.load(f)

stoi = vocab["stoi"]
itos = vocab["itos"]
vocab_size = vocab["vocab_size"]

def encode(s):
    return [stoi[c] for c in s if c in stoi]

def decode(lst):
    return ''.join([itos[str(i)] for i in lst])

def filter_output(text, banned_words):
    for word in banned_words:
        text = re.sub(r'\b' + re.escape(word) + r'\b', '*' * len(word), text, flags=re.IGNORECASE)
    return text



class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks   = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f     = nn.LayerNorm(n_embd)
        self.lm_head  = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits  = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss    = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=40):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = GPTLanguageModel()
model.load_state_dict(torch.load("doom_model.pt", map_location=device))
model.eval()
model = model.to(device)
print("Model loaded successfully!")

print("\nMFDOOM-GPT Lyric Generator")
print("=" * 40)
print("Commands:")
print("  Type a prompt and press Enter to generate")
print("  Type 'quit' to exit")
print("  Type 'settings' to change temperature and top_k")
print("=" * 40)

temperature = 0.7
top_k = 40
max_new_tokens = 500

while True:
    print(f"\n[temp={temperature}, top_k={top_k}, tokens={max_new_tokens}]")
    prompt = input("Enter prompt: ").strip()

    if prompt.lower() == 'quit':
        print("Peace.")
        break

    elif prompt.lower() == 'settings':
        try:
            temperature = float(input("Temperature (0.5=conservative, 1.5=wild): "))
            top_k = int(input("Top-k (20=focused, 80=diverse): "))
            max_new_tokens = int(input("How many characters to generate: "))
        except:
            print("Invalid input, keeping current settings")
        continue

    elif prompt == '':
        prompt = '[END]\n'

    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=max_new_tokens,
                               temperature=temperature, top_k=top_k)
    output = decode(generated[0].tolist())
    output = filter_output(output, banned_words)


    print("\n--- Generated ---")
    print(output)
    print("-" * 40)