"""Train the attention model; save the checkpoint with best validation cell accuracy."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import Attention
from evaluate import evaluate


def load(path, device):
    with np.load(path) as data:
        puzzles = torch.as_tensor(data['puzzles'].copy(), dtype=torch.long, device=device)
        solutions = torch.as_tensor(data['solutions'].copy(), dtype=torch.long, device=device)
    return puzzles, solutions


@torch.no_grad()
def validate(model, puzzles, solutions, batch_size):
    model.eval()
    correct = blanks = solved = 0
    for puzzle, solution in zip(puzzles.split(batch_size), solutions.split(batch_size)):
        mask = puzzle == 0
        prediction = model(puzzle).argmax(-1) + 1
        matches = prediction == solution
        correct += (matches & mask).sum().item()
        blanks += mask.sum().item()
        solved += (matches | ~mask).all(dim=1).sum().item()
    return {'cell_accuracy': correct / max(blanks, 1), 'solve_rate': solved / len(puzzles)}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    train_puzzles, train_solutions = load(Path(args.data_dir) / 'train.npz', device)
    val_puzzles, val_solutions = load(Path(args.data_dir) / 'val.npz', device)
    model = Attention().to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    steps = args.epochs * math.ceil(len(train_puzzles) / args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.learning_rate, total_steps=steps)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.sequential_val_size < 1 or args.sequential_val_every < 1:
        raise ValueError('Sequential validation size and frequency must be positive')
    best, best_sequential, history = -1, -1, []
    subset_puzzles = val_puzzles[:args.sequential_val_size]
    subset_solutions = val_solutions[:args.sequential_val_size]
    print(f'Sequential validation: {len(subset_puzzles):,} fixed puzzles every '
          f'{args.sequential_val_every} epochs and on the final epoch')
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_blanks = 0
        for indices in torch.randperm(len(train_puzzles), device=device).split(args.batch_size):
            puzzle, solution = train_puzzles[indices], train_solutions[indices]
            # Half the boards stay unchanged; the others have a random fraction of blanks filled.
            share = 2 * torch.rand(len(puzzle), 1, device=device) - 1
            puzzle = torch.where(torch.rand(puzzle.shape, device=device) < share, solution, puzzle)
            target = torch.where(puzzle == 0, solution - 1, -1)
            count = (target != -1).sum().item()
            if count == 0:
                raise ValueError('A training batch has no blank cells')
            logits = model(puzzle)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total_loss += loss.item() * count
            total_blanks += count
        metrics = validate(model, val_puzzles, val_solutions, args.eval_batch_size)
        record = {'epoch': epoch, 'train_loss': total_loss / total_blanks,
                  'seconds': time.perf_counter() - start, **metrics}
        print(f"Epoch {epoch:3d} | loss {record['train_loss']:.4f} | "
              f"val cells {metrics['cell_accuracy']:.2%} | val solved {metrics['solve_rate']:.2%} | "
              f"{record['seconds']:.1f}s", flush=True)
        if metrics['cell_accuracy'] > best:
            best = metrics['cell_accuracy']
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                        'validation': metrics, 'args': vars(args)}, output / 'best.pt')
        torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                    'validation': metrics, 'args': vars(args)}, output / 'last.pt')
        if epoch % args.sequential_val_every == 0 or epoch == args.epochs:
            sequential = evaluate(model, subset_puzzles, subset_solutions,
                                  args.eval_batch_size, 'one_at_a_time')
            record['one_at_a_time'] = sequential
            print(f"  One-at-a-time validation: cells {sequential['cell_accuracy']:.2%} | "
                  f"solved {sequential['solve_rate']:.2%}", flush=True)
            if sequential['solve_rate'] > best_sequential:
                best_sequential = sequential['solve_rate']
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                            'validation': sequential, 'args': vars(args)},
                           output / 'best_sequential.pt')
        history.append(record)
        (output / 'history.json').write_text(json.dumps(history, indent=2))
    print(f'Best validation cell accuracy: {best:.2%}')
    print(f'Best one-at-a-time validation solve rate: {best_sequential:.2%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='outputs')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--eval-batch-size', type=int, default=512)
    parser.add_argument('--sequential-val-size', type=int, default=2000)
    parser.add_argument('--sequential-val-every', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=0.004)
    parser.add_argument('--seed', type=int, default=0)
    train(parser.parse_args())
