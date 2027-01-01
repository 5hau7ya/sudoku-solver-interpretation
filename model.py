"""The attention-only Sudoku solver from the original project."""
import torch
from torch import nn


class BoardEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.digit = nn.Embedding(10, width)
        self.row = nn.Embedding(9, width)
        self.column = nn.Embedding(9, width)
        self.box = nn.Embedding(9, width)

    def forward(self, puzzles):
        cell = torch.arange(81, device=puzzles.device)
        row, column = cell // 9, cell % 9
        box = row // 3 * 3 + column // 3
        return self.digit(puzzles) + self.row(row) + self.column(column) + self.box(box)


class Block(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, cells):
        x = self.attention_norm(cells)
        cells = cells + self.attention(x, x, x, need_weights=False)[0]
        return cells + self.feedforward(cells)


class Attention(nn.Module):
    def __init__(self, width=128, blocks=4):
        super().__init__()
        self.embedding = BoardEmbedding(width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 9))

    def forward(self, puzzles):
        return self.output(self.blocks(self.embedding(puzzles)))
