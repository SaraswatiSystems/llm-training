"""
Text Dataset — NumPy backend.

Creates (input, target) pairs from tokenized text for language model training.
The target is the input shifted right by one position.
"""

import random
import numpy as np


class TextDataset:
    def __init__(self, token_ids, seq_len):
        self.seq_len = seq_len
        self.data = token_ids
        self.n_samples = max(0, (len(self.data) - 1) // seq_len)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        input_ids = self.data[start:end]
        target_ids = self.data[start + 1:end + 1]
        return input_ids, target_ids


class DataLoader:
    """Simple batched data loader with optional shuffling."""

    def __init__(self, dataset, batch_size, shuffle=False, drop_last=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        batch_inputs = []
        batch_targets = []

        for idx in indices:
            inp, tgt = self.dataset[idx]
            batch_inputs.append(inp)
            batch_targets.append(tgt)

            if len(batch_inputs) == self.batch_size:
                yield batch_inputs, batch_targets
                batch_inputs = []
                batch_targets = []

        if batch_inputs and not self.drop_last:
            yield batch_inputs, batch_targets


def create_dataloaders(token_ids, seq_len, batch_size, train_split=0.9):
    split_idx = int(len(token_ids) * train_split)
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    train_dataset = TextDataset(train_ids, seq_len)
    val_dataset = TextDataset(val_ids, seq_len)

    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False, drop_last=True)

    return train_loader, val_loader
