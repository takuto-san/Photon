"""Photon: generate with saved weights and their byte-BPE tokenizer."""
import sys
import torch
from train import Model, generate
from tokenizer import BPETokenizer, FORMAT

torch.set_num_threads(2)
if len(sys.argv) != 3:
    raise SystemExit('usage: python infer.py MODEL_PATH PROMPT')
checkpoint = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
saved_tokenizer = checkpoint.get('tokenizer', {})
if saved_tokenizer.get('format') != FORMAT:
    raise SystemExit('checkpoint does not contain a compatible Photon tokenizer')
tokenizer = BPETokenizer(saved_tokenizer['merges'])
if not sys.argv[2]:
    raise SystemExit('prompt must not be empty')
model = Model(tokenizer.vocab_size)
model.load_state_dict(checkpoint['state_dict'])
model.eval()
print(generate(model, tokenizer, sys.argv[2]))
