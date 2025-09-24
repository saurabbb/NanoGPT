# utils.py

import torch
import random


def load_data(path):
    """Load text data from file."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text


def create_vocabulary(text):
    """Create character-level vocabulary and mappings."""
    chars = sorted(list(set(text)))  # sorted unique characters
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}  # char -> int
    itos = {i: ch for i, ch in enumerate(chars)}  # int -> char
    return stoi, itos, vocab_size


def encode(stoi, text):
    """Encode string to list of integers."""
    return [stoi[c] for c in text]


def decode(itos, tokens):
    """Decode list of integers to string."""
    return ''.join([itos[i] for i in tokens])


def get_batch(stoi, data_path, block_size, batch_size, split='train'):
    """
    Get a batch of input-target pairs.

    Args:
        stoi: string-to-int mapping
        data_path: path to text file
        block_size: length of each sequence (context window)
        batch_size: number of sequences per batch
        split: 'train' or 'val'

    Returns:
        x: input tensor of shape (batch_size, block_size)
        y: target tensor of shape (batch_size, block_size)
    """
    text = load_data(data_path)
    data = torch.tensor(encode(stoi, text), dtype=torch.long)

    # Split into train/val
    n = int(0.9 * len(data))  # 90% train, 10% val
    data_split = data[:n] if split == 'train' else data[n:]

    # Generate random batches
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1:i + 1 + block_size] for i in ix])

    return x, y