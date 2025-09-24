# generate.py

import torch
from model import NanoGPT
from utils import load_data, create_vocabulary, decode

# Config
device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_path = 'data/input.txt'
model_path = 'nanoGPT_model.pth'


def main():
    # Load data to get vocab
    text = load_data(data_path)
    _, itos, vocab_size = create_vocabulary(text)

    # Load model
    model = NanoGPT(vocab_size=vocab_size, n_embd=64, block_size=32, head_size=64)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Generate!
    context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start with newline or space
    generated_tokens = model.generate(context, max_new_tokens=500)[0].tolist()
    generated_text = decode(itos, generated_tokens)

    print("Generated text:")
    print("=" * 50)
    print(generated_text)
    print("=" * 50)


if __name__ == '__main__':
    main()