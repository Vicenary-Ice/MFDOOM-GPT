import json

with open("doom_clean.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Total characters in dataset: {len(text)}")
print(f"Vocabulary size: {vocab_size} unique characters")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(lst):
    return ''.join([itos[i] for i in lst])

sample = "All caps when you spell the man name"
encoded = encode(sample)
decoded = decode(encoded)

print(f"\nSample text: {sample}")
print(f"Encoded: {encoded}")
print(f"Decoded: {decoded}")
print(f"Round trip successful: {sample == decoded}")

with open("vocab.json", "w") as f:
    json.dump({"stoi": stoi, "itos": itos, "vocab_size": vocab_size}, f)

print(f"\nVocabulary saved to vocab.json")