
from model import NanoGPT

vocab_size = 65  # from tiny Shakespeare
model = NanoGPT(vocab_size=vocab_size, n_embd=64, block_size=32)
print("Model created!")
print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")