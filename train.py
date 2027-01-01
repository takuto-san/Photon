"""Photon v0: tiny character-level causal Transformer, trained from random weights on CPU."""
import math
import os
import random
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.manual_seed(42)
random.seed(42)

# Synthetic combinations: hold out subject/action pairs, not individual characters.
subjects = ['ねこ', 'いぬ', 'とり', 'うさぎ', 'こども', 'せんせい', 'わたし', 'ともだち']
actions = ['ほんをよむ', 'みずをのむ', 'そらをみる', 'うたをうたう', 'はなをみる', 'みちをあるく']
times = ['あさ', 'ひる', 'よる']
train, test = [], []
for i, subject in enumerate(subjects):
    for j, action in enumerate(actions):
        for time in times:
            sentence = f'{time}、{subject}は{action}。\n'
            (test if (i + j) % 4 == 0 else train).append(sentence)
# Vocabulary is a predefined character inventory for this toy experiment.
chars = sorted(set(''.join(train + test)))
encode = {c: i for i, c in enumerate(chars)}
decode = {i: c for c, i in encode.items()}
block = 32

def batch(rows):
    # Each sentence contributes independently; padding is ignored in the loss.
    x = torch.zeros(len(rows), block, dtype=torch.long)
    y = torch.full((len(rows), block), -100, dtype=torch.long)
    for n, s in enumerate(rows):
        ids = [encode[c] for c in s]
        x[n, :len(ids)-1] = torch.tensor(ids[:-1])
        y[n, :len(ids)-1] = torch.tensor(ids[1:])
    return x, y

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(len(chars), 48)
        self.pos = nn.Embedding(block, 48)
        layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.0, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, len(chars))
    def forward(self, x):
        length = x.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.token(x) + self.pos(torch.arange(length, device=x.device))
        return self.head(self.norm(self.transformer(h, mask=mask)))

def loss_for(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1), ignore_index=-100)

@torch.no_grad()
def generate(model, prompt, count=20):
    ids = [encode[c] for c in prompt]
    for _ in range(count):
        x = torch.tensor([ids[-block:]])
        logits = model(x)[0, -1]
        next_id = torch.multinomial(F.softmax(logits / 0.8, dim=-1), 1).item()
        ids.append(next_id)
        if decode[next_id] == '\n':
            break
    return ''.join(decode[i] for i in ids).strip()

def main():
    model = Model()
    x_train, y_train = batch(train)
    x_test, y_test = batch(test)
    model.eval()
    with torch.no_grad():
        before = loss_for(model, x_test, y_test).item()
    print(f'device=cpu train={len(train)} heldout={len(test)} vocab={len(chars)} parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    print(f'heldout loss before={before:.4f}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.train()
    for step in range(400):
        idx = torch.randint(0, len(train), (24,))
        loss = loss_for(model, x_train[idx], y_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        train_loss = loss_for(model, x_train, y_train).item()
        after = loss_for(model, x_test, y_test).item()
    print(f'train loss after={train_loss:.4f} heldout loss after={after:.4f}', flush=True)
    print(f'heldout perplexity before={math.exp(before):.2f} after={math.exp(after):.2f}', flush=True)
    for prompt in ['あさ、ねこは', 'よる、ともだちは', 'ひる、いぬは']:
        print(f'generate: {generate(model, prompt)}', flush=True)
    assert after < before * 0.7, 'heldout loss did not improve sufficiently'
    output = os.environ.get('MODEL_OUTPUT')
    if output:
        torch.save({'state_dict': model.state_dict(), 'chars': chars}, output)
        print(f'model saved to {output}', flush=True)

if __name__ == '__main__':
    main()
