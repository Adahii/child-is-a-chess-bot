import math
import chess

# Big score for checkmates (centipawns)
MATE_SCORE = 10**7
INF = 10**9

# Global transposition table: key -> score
# key = (fen, depth, color)
TT = {}

# Simple piece values (centipawns)
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320 if hasattr(chess, "KNIGHT") else chess.KNIGHT and 320,  # safety
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # handled via mate scores
}

# Piece-square tables, from White's perspective
PAWN_TABLE = [
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  25,  25,  10,   5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -20, -20,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_TABLE = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_TABLE = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10,   0,   0,  0,  0,   0,   0, -10,
    -10,   0,   5,  5,  5,   5,   0, -10,
     -5,   0,   5,  5,  5,   5,   0,  -5,
      0,   0,   5,  5,  5,   5,   0,  -5,
    -10,   5,   5,  5,  5,   5,   0, -10,
    -10,   0,   5,  0,  0,   0,   0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]

KING_TABLE_MID = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
]


def _psq_value(piece: chess.Piece, square: chess.Square) -> int:
    index = square
    color = piece.color

    if piece.piece_type == chess.PAWN:
        table = PAWN_TABLE
    elif piece.piece_type == chess.KNIGHT:
        table = KNIGHT_TABLE
    elif piece.piece_type == chess.BISHOP:
        table = BISHOP_TABLE
    elif piece.piece_type == chess.ROOK:
        table = ROOK_TABLE
    elif piece.piece_type == chess.QUEEN:
        table = QUEEN_TABLE
    elif piece.piece_type == chess.KING:
        table = KING_TABLE_MID
    else:
        return 0

    if color == chess.WHITE:
        return table[index]
    else:
        mirrored_index = chess.square_mirror(square)
        return -table[mirrored_index]


def evaluate(board: chess.Board) -> int:
    """
    Static eval from White's perspective.
    Positive = White better, Negative = Black better.
    (Checkmate is handled in negamax/quiescence, not here.)
    """
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for square, piece in board.piece_map().items():
        base = PIECE_VALUES.get(piece.piece_type, 0)
        psq = _psq_value(piece, square)
        if piece.color == chess.WHITE:
            score += base + psq
        else:
            score -= base + psq

    return score


def _order_moves(board: chess.Board, moves):
    """
    Simple move ordering: captures first.
    """
    def move_score(m: chess.Move):
        return 10 if board.is_capture(m) else 0

    return sorted(moves, key=move_score, reverse=True)


def quiescence(board: chess.Board, alpha: int, beta: int, color: int, ply: int) -> int:
    """
    Quiescence search in negamax form.
    color = +1 if we want eval from side-to-move's POV,
            -1 for the opposite.
    """
    # Handle terminal states here as well (just to be safe)
    if board.is_checkmate():
        # Side to move is mated
        return -color * (MATE_SCORE - ply)
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    stand_pat = color * evaluate(board)

    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat

    capture_moves = [m for m in board.legal_moves if board.is_capture(m)]
    if not capture_moves:
        return stand_pat

    capture_moves = _order_moves(board, capture_moves)

    for move in capture_moves:
        board.push(move)
        score = -quiescence(board, -beta, -alpha, -color, ply + 1)
        board.pop()

        if score >= beta:
            return score
        if score > alpha:
            alpha = score

    return alpha


def negamax(board: chess.Board, depth: int, alpha: int, beta: int, color: int, ply: int = 0) -> int:
    """
    Negamax with alpha-beta, transposition table, null-move pruning, and quiescence.

    color = +1 if the side to move is the "maximizing" side,
            -1 otherwise.
    ply   = distance from the root (used for mate distance).
    """
    # Use FEN as a universal key (slower than zobrist, but works everywhere)
    key = (board.fen(), depth, color)
    if key in TT:
        return TT[key]

    # Terminal states
    if board.is_checkmate():
        val = -color * (MATE_SCORE - ply)
        TT[key] = val
        return val

    if board.is_stalemate() or board.is_insufficient_material():
        TT[key] = 0
        return 0

    # Depth 0 -> quiescence
    if depth == 0:
        val = quiescence(board, alpha, beta, color, ply)
        TT[key] = val
        return val

    # Count non-king pieces (for null-move / endgame heuristics)
    non_king_pieces = sum(
        1 for p in board.piece_map().values()
        if p.piece_type != chess.KING
    )

    # Null-move pruning
    if depth >= 3 and non_king_pieces > 6 and not board.is_check():
        # R = reduction
        R = 2
        board.push(chess.Move.null())
        score = -negamax(board, depth - 1 - R, -beta, -beta + 1, -color, ply + 1)
        board.pop()
        if score >= beta:
            TT[key] = score
            return score

    best = -INF
    moves = _order_moves(board, list(board.legal_moves))

    if not moves:
        # No legal moves but not checkmate/stalemate (very rare); fall back to static eval
        val = color * evaluate(board)
        TT[key] = val
        return val

    for move in moves:
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha, -color, ply + 1)
        board.pop()

        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    TT[key] = best
    return best
