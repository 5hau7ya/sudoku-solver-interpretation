"""Prepare reproducible train, validation, and test splits from sudoku-3m.csv."""
import argparse
from pathlib import Path
import numpy as np


def to_digits(boards):
    chars = np.frombuffer(boards.tobytes(), dtype=np.uint8).reshape(-1, 81)
    return np.where(chars == ord('.'), 0, chars - ord('0')).astype(np.uint8)


def prepare(csv_path, output_dir, train_size=500_000, val_size=10_000, test_size=20_000, seed=0):
    rows = np.loadtxt(
        csv_path, delimiter=',', skiprows=1, usecols=(1, 2, 4),
        dtype=[('puzzle', 'S81'), ('solution', 'S81'), ('difficulty', 'f4')],
    )
    rows = np.atleast_1d(rows)
    # Reserve validation and test first so changing train_size keeps them fixed.
    sizes = {'val': val_size, 'test': test_size, 'train': train_size}
    if min(sizes.values()) < 1 or sum(sizes.values()) > len(rows):
        raise ValueError(f'Requested split sizes {sizes} for {len(rows):,} rows')
    order = np.random.default_rng(seed).permutation(len(rows))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for name, size in sizes.items():
        split = rows[order[start:start + size]]
        puzzles, solutions = to_digits(split['puzzle']), to_digits(split['solution'])
        if np.any(puzzles > 9) or np.any((solutions < 1) | (solutions > 9)):
            raise ValueError('Expected 81-character puzzles using . for blanks and digit solutions')
        if np.any((puzzles != 0) & (puzzles != solutions)):
            raise ValueError('Some clues do not match their solutions')
        np.savez(output_dir / f'{name}.npz', puzzles=puzzles, solutions=solutions,
                 difficulty=split['difficulty'])
        print(f'{name}: {len(split):,} puzzles')
        start += size


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--train-size', type=int, default=500_000)
    parser.add_argument('--val-size', type=int, default=10_000)
    parser.add_argument('--test-size', type=int, default=20_000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    prepare(args.csv, args.output_dir, args.train_size, args.val_size, args.test_size, args.seed)
