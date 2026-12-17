"""Datasets and batching.
    ds = ml.TokenDataset(list(open("text.txt", "rb").read()), T=32)
    for xs, ys, B, T in ml.DataLoader(ds, batch_size=8, shuffle=True, collate_fn=ml.data.lm_collate):
        loss = ml.cross_entropy(model(xs, B, T), ys)"""
import random


class Dataset:
    """Subclass and define __len__ and __getitem__."""

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, i):
        raise NotImplementedError


class ListDataset(Dataset):
    """ListDataset(xs)  or  ListDataset(xs, ys, ...) returning tuples."""

    def __init__(self, *columns):
        if not columns or any(len(c) != len(columns[0]) for c in columns):
            raise ValueError("ListDataset needs columns of equal length")
        self.columns = columns

    def __len__(self):
        return len(self.columns[0])

    def __getitem__(self, i):
        row = tuple(c[i] for c in self.columns)
        return row[0] if len(row) == 1 else row


class TokenDataset(Dataset):
    """Next-token training windows: item i is (tokens[s:s+T], tokens[s+1:s+T+1])."""

    def __init__(self, tokens, T, stride=None):
        if len(tokens) < T + 1:
            raise ValueError("need at least T + 1 tokens")
        self.tokens, self.T, self.stride = tokens, T, stride or T

    def __len__(self):
        return (len(self.tokens) - self.T - 1) // self.stride + 1

    def __getitem__(self, i):
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        s = (i % len(self)) * self.stride
        return list(self.tokens[s:s + self.T]), list(self.tokens[s + 1:s + self.T + 1])


def default_collate(samples):
    """A list of tuples becomes a tuple of lists; anything else stays a list."""
    if isinstance(samples[0], tuple):
        return tuple(list(c) for c in zip(*samples))
    return list(samples)


def lm_collate(samples):
    """TokenDataset samples -> (flat xs, flat ys, B, T), ready for the models."""
    xs = [t for x, _ in samples for t in x]
    ys = [t for _, y in samples for t in y]
    return xs, ys, len(samples), len(samples[0][0])


def pad_collate(samples):
    """Token lists of different lengths -> (xs, ys, lens, B, T), see ml.pad_batch."""
    from .train import pad_batch
    return pad_batch(samples)


class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False, collate_fn=default_collate, seed=0):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle
        self.drop_last, self.collate_fn = drop_last, collate_fn
        self.rng = random.Random(seed)

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            self.rng.shuffle(order)
        for i in range(len(self)):
            yield self.collate_fn([self.dataset[j] for j in order[i * self.batch_size:(i + 1) * self.batch_size]])
