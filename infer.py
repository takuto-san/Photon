"""Photon v0: generate a continuation with saved weights and a known-character prompt."""
import sys
import torch
from train import Model, chars, generate

torch.set_num_threads(2)
if len(sys.argv) != 3:
    raise SystemExit('usage: python infer.py MODEL_PATH PROMPT')
checkpoint = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
if checkpoint['chars'] != chars:
    raise SystemExit('model vocabulary does not match this code')
unknown = sorted(set(sys.argv[2]) - set(chars))
if unknown or not sys.argv[2]:
    raise SystemExit('prompt contains unsupported characters or is empty: ' + ''.join(unknown))
model = Model()
model.load_state_dict(checkpoint['state_dict'])
model.eval()
print(generate(model, sys.argv[2]))
