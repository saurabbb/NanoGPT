# test_phase2.py
from utils import load_data, create_vocabulary, encode, decode,get_batch

text = load_data('data/input.txt')
print(f"Dataset length: {len(text)} characters")
print("First 100 characters:")
print(text[:100])

stoi, itos, vocab_size = create_vocabulary(text)
print(f"\nVocabulary size: {vocab_size}")
print("Sample vocab:", ''.join(list(stoi.keys())[:20]))

# Test round-trip
sample = "Hello world!"
encoded = encode(stoi, sample)
decoded = decode(itos, encoded)
print(f"\nOriginal:  {sample}")
print(f"Encoded:   {encoded}")
print(f"Decoded:   {decoded}")

text = load_data('data/input.txt')
stoi, itos, vocab_size = create_vocabulary(text)

# Get a sample batch
block_size = 8
batch_size = 4
x, y = get_batch(stoi, 'data/input.txt', block_size, batch_size, split='train')

print("Sample input batch (x):")
print(x)
print("\nSample target batch (y):")
print(y)

# Decode first sequence to see what it looks like
print("\nDecoded input (first row):")
print(''.join([itos[i.item()] for i in x[0]]))
print("Decoded target (first row):")
print(''.join([itos[i.item()] for i in y[0]]))