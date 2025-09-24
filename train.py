
import torch
import torch.nn as nn
from model import NanoGPT
from utils import load_data, create_vocabulary, get_batch

# Hyperparameters (you can tweak these later)
batch_size = 64
block_size = 32
max_iters = 1000
eval_interval = 200
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200


def estimate_loss(model, stoi, data_path):
    """Estimate train and val loss over multiple batches."""
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(stoi, data_path, block_size, batch_size, split=split)
            X, Y = X.to(device), Y.to(device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def main():
    # Load data and create vocab
    data_path = 'data/input.txt'
    text = load_data(data_path)
    stoi, itos, vocab_size = create_vocabulary(text)

    # Create model
    model = NanoGPT(vocab_size=vocab_size, n_embd=64, block_size=block_size, head_size=64)
    model = model.to(device)
    print(f"Model moved to {device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Training loop
    for iter in range(max_iters):
        # Evaluate loss periodically
        if iter % eval_interval == 0:
            losses = estimate_loss(model, stoi, data_path)
            print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # Get batch
        xb, yb = get_batch(stoi, data_path, block_size, batch_size, split='train')
        xb, yb = xb.to(device), yb.to(device)

        # Forward + backward
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save model
    torch.save(model.state_dict(), 'nanoGPT_model.pth')
    print("Model saved as 'nanoGPT_model.pth'")


if __name__ == '__main__':
    main()