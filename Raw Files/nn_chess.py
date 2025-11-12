import itertools
from typing import Optional, Tuple

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# --------- Board encoding ---------
# 12 planes for pieces (white/black x 6 types)
# + 1 plane for side to move (all 1 if white to move, 0 if black)
# => total 13 x 8 x 8

piece_to_plane = {
    (chess.PAWN,   True): 0,
    (chess.KNIGHT, True): 1,
    (chess.BISHOP, True): 2,
    (chess.ROOK,   True): 3,
    (chess.QUEEN,  True): 4,
    (chess.KING,   True): 5,
    (chess.PAWN,   False): 6,
    (chess.KNIGHT, False): 7,
    (chess.BISHOP, False): 8,
    (chess.ROOK,   False): 9,
    (chess.QUEEN,  False): 10,
    (chess.KING,   False): 11,
}

def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """
    Encode a chess.Board as a (13, 8, 8) tensor:
      - planes 0..11: piece locations
      - plane 12: side to move (all 1 if white, all 0 if black)
    """
    planes = torch.zeros(13, 8, 8, dtype=torch.float32)

    # Piece planes
    for square, piece in board.piece_map().items():
        plane_idx = piece_to_plane[(piece.piece_type, piece.color)]
        rank = chess.square_rank(square)
        file = chess.square_file(square)
        planes[plane_idx, rank, file] = 1.0

    # Side-to-move plane
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0
    else:
        planes[12, :, :] = 0.0

    return planes

# --------- Move encoding (from, to) ---------

all_moves = [(f, t) for f, t in itertools.product(range(64), range(64))]
move_to_index = { (f, t): i for i, (f, t) in enumerate(all_moves) }

def move_to_idx(move: chess.Move) -> int:
    # Promotions are collapsed: any promotion with same from/to shares index
    return move_to_index[(move.from_square, move.to_square)]

# --------- Policy Network ---------

class ChessPolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Input channels now 13 (12 piece planes + 1 side-to-move plane)
        self.conv1 = nn.Conv2d(13, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 64 * 64)  # 4096 = 64 from * 64 to

    def forward(self, x):
        # x: (batch_size, 13, 8, 8)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        return logits  # (batch_size, 4096)

# --------- Elo helpers ---------

ELO_KEYS_WHITE = ["WhiteElo", "WhiteRating"]
ELO_KEYS_BLACK = ["BlackElo", "BlackRating"]

def _parse_elo(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip()
    if not value or value == "?" or value.lower() == "none":
        return None
    try:
        return int(value)
    except ValueError:
        return None

def _get_game_elos(game) -> Tuple[Optional[int], Optional[int]]:
    headers = game.headers
    w_elo = None
    b_elo = None
    for key in ELO_KEYS_WHITE:
        if key in headers:
            w_elo = _parse_elo(headers.get(key))
            if w_elo is not None:
                break
    for key in ELO_KEYS_BLACK:
        if key in headers:
            b_elo = _parse_elo(headers.get(key))
            if b_elo is not None:
                break
    return w_elo, b_elo

# --------- Dataset from PGN (with Elo filter) ---------

class PGNDataset(Dataset):
    def __init__(
        self,
        pgn_path: str,
        max_games: Optional[int] = None,
        min_elo: Optional[int] = None,
    ):
        import chess.pgn  # local import

        self.positions = []
        self.labels = []

        used_games = 0
        seen_games = 0

        with open(pgn_path, "r", encoding="utf-8") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                seen_games += 1

                # Elo filter
                if min_elo is not None and min_elo > 0:
                    w_elo, b_elo = _get_game_elos(game)
                    # Require BOTH players to meet min_elo
                    if w_elo is None or b_elo is None:
                        continue
                    if w_elo < min_elo or b_elo < min_elo:
                        continue

                used_games += 1
                if max_games is not None and used_games > max_games:
                    break

                board = game.board()
                for move in game.mainline_moves():
                    x = board_to_tensor(board)
                    idx = move_to_idx(move)
                    self.positions.append(x)
                    self.labels.append(idx)
                    board.push(move)

        if not self.positions:
            raise ValueError(
                "No positions extracted from PGN. "
                "Possible reasons: empty file, too-strict Elo filter, or missing Elo headers."
            )

        self.positions = torch.stack(self.positions)              # (N, 13, 8, 8)
        self.labels = torch.tensor(self.labels, dtype=torch.long) # (N,)

        print(
            "PGNDataset: Seen games = {}, Used games (after Elo filter) = {}, Positions = {}".format(
                seen_games, used_games, len(self.labels)
            )
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.positions[idx], self.labels[idx]

# --------- Inference helpers ---------

def choose_move(
    board: chess.Board,
    model: ChessPolicyNet,
    device: Optional[torch.device] = None
) -> Optional[chess.Move]:
    """
    Simple one-step policy move (no search).
    Kept for viewer / debugging, but your play bot will use search.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    with torch.no_grad():
        x = board_to_tensor(board).unsqueeze(0).to(device)
        logits = model(x)[0].cpu()

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None

    best_move = None
    best_score = float("-inf")
    for move in legal_moves:
        idx = move_to_idx(move)
        score = float(logits[idx].item())
        if score > best_score:
            best_score = score
            best_move = move
    return best_move

def load_model(path: str, device: Optional[torch.device] = None) -> ChessPolicyNet:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChessPolicyNet().to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model
