import sys
import json
import re

import torch

from model import GPTLanguageModel

banned_words = ["fuck", "shit", "bitch", "cunt", "ass", "pussy", "dick", "cock", "cum", "fag", "faggot", "faggotty", "nigga", "Nigga"]

device = 'cuda' if torch.cuda.is_available() else 'cpu'

try:
    with open("vocab.json", "r") as f:
        vocab = json.load(f)
except FileNotFoundError:
    sys.exit("vocab.json not found. Run tokenizer.py first.")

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


# The model and its hyperparameters live in model.py, shared with train.py
model = GPTLanguageModel(vocab_size)
try:
    model.load_state_dict(torch.load("doom_model.pt", map_location=device, weights_only=True))
except FileNotFoundError:
    sys.exit("doom_model.pt not found. Run train.py first.")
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
            new_temperature = float(input("Temperature (0.5=conservative, 1.5=wild): "))
            new_top_k = int(input("Top-k (20=focused, 80=diverse): "))
            new_max_new_tokens = int(input("How many characters to generate: "))
            if new_temperature <= 0 or new_top_k < 1 or new_max_new_tokens < 1:
                raise ValueError
            temperature, top_k, max_new_tokens = new_temperature, new_top_k, new_max_new_tokens
        except ValueError:
            print("Invalid input, keeping current settings")
        continue

    # An empty prompt, or one with no characters the model knows, starts a new song
    if not encode(prompt):
        prompt = '[END]\n'

    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=max_new_tokens,
                               temperature=temperature, top_k=top_k)
    output = decode(generated[0].tolist())
    output = filter_output(output, banned_words)


    print("\n--- Generated ---")
    print(output)
    print("-" * 40)
