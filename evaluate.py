"""Evaluate predictions made all at once and greedily one cell at a time."""
import argparse
import json
from pathlib import Path
import torch
from model import Attention


@torch.no_grad()
def fill_one_by_one(model, boards):
    boards = boards.clone()
    while (boards == 0).any():
        confidence, digit = model(boards).softmax(-1).max(-1)
        index = confidence.masked_fill(boards != 0, -1).argmax(1, keepdim=True)
        current = boards.gather(1, index)
        chosen = digit.gather(1, index) + 1
        boards.scatter_(1, index, torch.where(current == 0, chosen, current))
    return boards


@torch.no_grad()
def evaluate(model, puzzles, solutions, batch_size, method):
    model.eval()
    correct = blanks = solved = 0
    for puzzle, solution in zip(puzzles.split(batch_size), solutions.split(batch_size)):
        mask = puzzle == 0
        if method == 'all_at_once':
            answer = torch.where(mask, model(puzzle).argmax(-1) + 1, puzzle)
        else:
            answer = fill_one_by_one(model, puzzle)
        matches = answer == solution
        correct += (matches & mask).sum().item()
        blanks += mask.sum().item()
        solved += (matches | ~mask).all(dim=1).sum().item()
    return {'puzzles': len(puzzles), 'blank_cells': blanks,
            'cell_accuracy': correct / max(blanks, 1), 'solve_rate': solved / len(puzzles)}


if __name__ == '__main__':
    from train import load
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--checkpoint', default='outputs/best.pt')
    parser.add_argument('--output', default='outputs/test_results.json')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--limit', type=int, default=None, help='Optional number of puzzles for a quicker check')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    puzzles, solutions = load(Path(args.data_dir) / f'{args.split}.npz', device)
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        puzzles, solutions = puzzles[:args.limit], solutions[:args.limit]
    model = Attention().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    results = {method: evaluate(model, puzzles, solutions, args.batch_size, method)
               for method in ('all_at_once', 'one_at_a_time')}
    print(json.dumps(results, indent=2))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
