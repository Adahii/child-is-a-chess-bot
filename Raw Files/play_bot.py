import os
import tkinter as tk
from tkinter import messagebox

import chess
import torch

from nn_chess import load_model, board_to_tensor, move_to_idx
from engine import negamax, INF  # negamax search + big INF constant

SQUARE_SIZE = 80
BOARD_SIZE = SQUARE_SIZE * 8

# How many top NN moves to prioritize at root
ROOT_TOP_K = 5  # smaller = faster, deeper search on fewer quiet moves

# Unicode pieces for a cleaner board look
UNICODE_PIECES = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
}

# Piece values for material display (simple)
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def choose_search_depth(board: chess.Board) -> int:
    """
    Choose search depth based on how many non-king pieces remain.
    Tuned for speed on a laptop: aim for depth 4–6.
    """
    non_king_pieces = sum(
        1 for p in board.piece_map().values()
        if p.piece_type != chess.KING
    )

    if non_king_pieces > 10:
        return 4   # busy middlegame
    elif non_king_pieces > 6:
        return 5   # simplified middlegame / early endgame
    else:
        return 6   # simple endgames, can search deeper


def is_tactical_move(board: chess.Board, move: chess.Move) -> bool:
    """
    Returns True if the move is a capture or gives check.
    Uses board.gives_check if available; falls back to a push/pop check.
    """
    if board.is_capture(move):
        return True

    # Prefer fast built-in if available
    if hasattr(board, "gives_check"):
        try:
            return board.gives_check(move)
        except Exception:
            pass

    # Fallback: simulate
    board.push(move)
    in_check = board.is_check()
    board.pop()
    return in_check


class PlayVsBotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Play vs NN + Negamax Chess Bot")

        # Chess state
        self.board = chess.Board()
        self.user_color = chess.WHITE
        self.game_over = False
        self.last_move = None  # type: chess.Move | None

        # Material tracking
        self.material_white = 0
        self.material_black = 0

        # Drag & drop state
        self.dragging = False
        self.drag_from_square = None
        self.drag_piece_symbol = None
        self.drag_x = 0
        self.drag_y = 0

        # NN model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._try_load_model("chess_policy.pt")

        # UI
        self._build_ui()
        self._draw_board()
        self._maybe_bot_move_at_start()

    # ---------- Model loading ----------

    def _try_load_model(self, path: str):
        if os.path.exists(path):
            try:
                self.model = load_model(path, device=self.device)
                print(f"Loaded NN model from {path}")
            except Exception as e:
                print(f"Failed to load model from {path}: {e}")
                self.model = None
        else:
            print(f"No model file '{path}' found. Bot will not move without NN.")
            self.model = None

    # ---------- UI ----------

    def _build_ui(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, pady=5)

        self.status_var = tk.StringVar(value=self._status_text())
        status_label = tk.Label(top_frame, textvariable=self.status_var, font=("Arial", 12))
        status_label.pack()

        # Material label
        self.material_var = tk.StringVar(value="Material: You +0")
        material_label = tk.Label(top_frame, textvariable=self.material_var, font=("Arial", 11))
        material_label.pack()

        color_frame = tk.Frame(self.root)
        color_frame.pack(pady=5)

        tk.Label(color_frame, text="Play as:").pack(side=tk.LEFT, padx=5)

        self.color_var = tk.StringVar(value="white")
        rb_white = tk.Radiobutton(
            color_frame, text="White", variable=self.color_var,
            value="white", command=self._on_color_change
        )
        rb_black = tk.Radiobutton(
            color_frame, text="Black", variable=self.color_var,
            value="black", command=self._on_color_change
        )
        rb_white.pack(side=tk.LEFT, padx=5)
        rb_black.pack(side=tk.LEFT, padx=5)

        reset_btn = tk.Button(color_frame, text="New Game", command=self.new_game)
        reset_btn.pack(side=tk.LEFT, padx=10)

        self.canvas = tk.Canvas(self.root, width=BOARD_SIZE, height=BOARD_SIZE)
        self.canvas.pack(padx=10, pady=10)

        # Drag & drop bindings
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

    def _status_text(self):
        if self.game_over:
            if self.board.is_checkmate():
                winner = "White" if not self.board.turn else "Black"
                return f"Checkmate! {winner} wins."
            elif self.board.is_stalemate():
                return "Stalemate."
            elif self.board.is_insufficient_material():
                return "Draw: insufficient material."
            elif self.board.can_claim_threefold_repetition():
                return "Draw: threefold repetition (claimable)."
            elif self.board.can_claim_fifty_moves():
                return "Draw: 50-move rule (claimable)."
            else:
                return "Game over."
        else:
            turn = "White" if self.board.turn else "Black"
            side = "White" if self.user_color == chess.WHITE else "Black"
            base = f"{turn} to move. You are {side}."
            if self.model is None:
                base += " (NN model missing.)"
            else:
                base += " (NN + search ready.)"
            return base

    # ---------- Material helpers ----------

    def _update_material_for_move(self, move: chess.Move):
        """
        Update material counts based on captured piece (if any).
        Called BEFORE board.push(move).
        """
        captured_piece = None

        # En passant
        if self.board.is_en_passant(move):
            to_file = chess.square_file(move.to_square)
            from_rank = chess.square_rank(move.from_square)
            captured_square = chess.square(to_file, from_rank)
            captured_piece = self.board.piece_at(captured_square)
        else:
            captured_piece = self.board.piece_at(move.to_square)

        if captured_piece is not None:
            value = PIECE_VALUES.get(captured_piece.piece_type, 0)
            if value <= 0:
                return
            if captured_piece.color == chess.WHITE:
                self.material_black += value
            else:
                self.material_white += value

        self._update_material_label()

    def _update_material_label(self):
        if self.user_color == chess.WHITE:
            diff = self.material_white - self.material_black
        else:
            diff = self.material_black - self.material_white
        self.material_var.set(f"Material: You {diff:+d}")

    # ---------- Game control ----------

    def new_game(self):
        self.board = chess.Board()
        self.last_move = None
        self.game_over = False
        self.dragging = False
        self.drag_from_square = None
        self.drag_piece_symbol = None

        self.material_white = 0
        self.material_black = 0
        self._update_material_label()

        self._draw_board()
        self.status_var.set(self._status_text())
        self._maybe_bot_move_at_start()

    def _on_color_change(self):
        # Only allow changing color at the very start
        if self.board.move_stack:
            messagebox.showinfo(
                "Cannot change color",
                "You can only change color at the start of a new game."
            )
            self.color_var.set("white" if self.user_color == chess.WHITE else "black")
            return

        self.user_color = chess.WHITE if self.color_var.get() == "white" else chess.BLACK
        self._update_material_label()
        self.status_var.set(self._status_text())
        self._maybe_bot_move_at_start()

    def _maybe_bot_move_at_start(self):
        if not self.board.move_stack and self.model is not None:
            if self.board.turn != self.user_color:
                self.root.after(200, self._bot_move)

    # ---------- Promotion helper ----------

    def _choose_promotion_piece(self, color: bool) -> int:
        choice = {"piece": chess.QUEEN}

        win = tk.Toplevel(self.root)
        win.title("Promote pawn")
        win.transient(self.root)
        win.grab_set()

        label_text = "Promote to ({}):".format("White" if color == chess.WHITE else "Black")
        tk.Label(win, text=label_text, font=("Arial", 11)).pack(padx=10, pady=8)

        def set_choice(ptype: int):
            choice["piece"] = ptype
            win.destroy()

        btn_frame = tk.Frame(win)
        btn_frame.pack(padx=10, pady=8)

        tk.Button(btn_frame, text="Queen", width=8,
                  command=lambda: set_choice(chess.QUEEN)).grid(row=0, column=0, padx=4, pady=2)
        tk.Button(btn_frame, text="Rook", width=8,
                  command=lambda: set_choice(chess.ROOK)).grid(row=0, column=1, padx=4, pady=2)
        tk.Button(btn_frame, text="Bishop", width=8,
                  command=lambda: set_choice(chess.BISHOP)).grid(row=1, column=0, padx=4, pady=2)
        tk.Button(btn_frame, text="Knight", width=8,
                  command=lambda: set_choice(chess.KNIGHT)).grid(row=1, column=1, padx=4, pady=2)

        win.update_idletasks()
        root_x = self.root.winfo_rootx()
        root_y = self.root.winfo_rooty()
        root_w = self.root.winfo_width()
        root_h = self.root.winfo_height()
        win_w = win.winfo_width()
        win_h = win.winfo_height()
        x = root_x + (root_w - win_w) // 2
        y = root_y + (root_h - win_h) // 2
        win.geometry(f"+{x}+{y}")

        self.root.wait_window(win)
        return choice["piece"]

    # ---------- Drag & drop ----------

    def on_mouse_down(self, event):
        if self.game_over:
            return
        if self.board.turn != self.user_color:
            return

        col = event.x // SQUARE_SIZE
        row = 7 - (event.y // SQUARE_SIZE)
        if not (0 <= col < 8 and 0 <= row < 8):
            return

        square = chess.square(col, row)
        piece = self.board.piece_at(square)
        if piece is None or piece.color != self.user_color:
            return

        self.dragging = True
        self.drag_from_square = square
        self.drag_piece_symbol = piece.symbol()
        self.drag_x = event.x
        self.drag_y = event.y

        self._draw_board()
        self._draw_dragging_piece()

    def on_mouse_drag(self, event):
        if not self.dragging:
            return
        self.drag_x = event.x
        self.drag_y = event.y

        self._draw_board()
        self._draw_dragging_piece()

    def on_mouse_up(self, event):
        if not self.dragging:
            return

        from_sq = self.drag_from_square
        self.dragging = False
        self.drag_from_square = None
        self.drag_piece_symbol = None

        col = event.x // SQUARE_SIZE
        row = 7 - (event.y // SQUARE_SIZE)
        if not (0 <= col < 8 and 0 <= row < 8):
            self._draw_board()
            self.status_var.set("Move cancelled. " + self._status_text())
            return

        to_sq = chess.square(col, row)

        if from_sq is None:
            self._draw_board()
            return

        piece = self.board.piece_at(from_sq)
        if piece is None or piece.color != self.user_color:
            self._draw_board()
            return

        move = chess.Move(from_sq, to_sq)

        # Promotion
        if piece.piece_type == chess.PAWN:
            last_rank = 7 if piece.color == chess.WHITE else 0
            if chess.square_rank(to_sq) == last_rank:
                promo_piece = self._choose_promotion_piece(piece.color)
                move = chess.Move(from_sq, to_sq, promotion=promo_piece)

        if move not in self.board.legal_moves:
            self._draw_board()
            self.status_var.set("Illegal move. " + self._status_text())
            return

        self._update_material_for_move(move)
        self.board.push(move)
        self.last_move = move
        self._draw_board()

        if self._check_game_over():
            return

        self.root.after(200, self._bot_move)

    # ---------- Bot move: NN-guided + negamax + ALWAYS check tactics ----------

    def _bot_move(self):
        if self.game_over:
            return
        if self.board.turn == self.user_color:
            return
        if self.model is None:
            self.status_var.set("NN model missing; bot cannot move.")
            return

        legal_moves = list(self.board.legal_moves)
        if not legal_moves:
            self._check_game_over()
            return

        # 1) Use NN at the root to score ALL legal moves
        with torch.no_grad():
            x = board_to_tensor(self.board).unsqueeze(0).to(self.device)
            logits = self.model(x)[0].cpu()

        scored_moves = []
        score_map = {}
        for m in legal_moves:
            idx = move_to_idx(m)
            score = float(logits[idx].item())
            scored_moves.append((score, m))
            score_map[m] = score

        # Sort by NN preference
        scored_moves.sort(key=lambda t: t[0], reverse=True)
        nn_top_moves = [m for _, m in scored_moves[:ROOT_TOP_K]]

        # 2) Add ALL captures and ALL checking moves so tactics are always considered
        tactical_moves = [m for m in legal_moves if is_tactical_move(self.board, m)]

        candidate_set = set(nn_top_moves) | set(tactical_moves)
        if not candidate_set:
            # Extremely unlikely: fall back to top NN move
            candidate_moves = [scored_moves[0][1]]
        else:
            candidate_moves = list(candidate_set)

        # Sort candidates again by NN score (so search hits the most promising first)
        candidate_moves.sort(key=lambda m: score_map.get(m, -1e9), reverse=True)

        # 3) Choose depth dynamically (deeper in simpler positions)
        search_depth = choose_search_depth(self.board)

        # Slightly deepen if in check (tactical)
        if self.board.is_check():
            search_depth += 1

        best_eval = -INF
        best_move = None

        # 4) For each candidate, do negamax search with TT, null-move, quiescence
        for m in candidate_moves:
            self.board.push(m)

            # color = +1 if side to move is White at this node, else -1
            color = 1 if self.board.turn == chess.WHITE else -1

            # Negamax returns evaluation from the perspective of the side to move,
            # so we flip the sign to get the value for the original side.
            eval_ = -negamax(self.board, search_depth - 1, -INF, INF, color, ply=1)

            self.board.pop()

            if eval_ > best_eval:
                best_eval = eval_
                best_move = m

        if best_move is None:
            # Fallback: top NN move
            best_move = scored_moves[0][1]

        self._update_material_for_move(best_move)
        self.board.push(best_move)
        self.last_move = best_move
        self._draw_board()
        self._check_game_over()

    def _check_game_over(self) -> bool:
        if self.board.is_game_over():
            self.game_over = True
            result = self.board.result(claim_draw=True)
            msg = f"Game over. Result: {result}"
            self.status_var.set(self._status_text() + " " + msg)
            messagebox.showinfo("Game Over", msg)
            return True
        else:
            self.status_var.set(self._status_text())
            return False

    # ---------- Drawing ----------

    def _draw_board(self):
        self.canvas.delete("all")

        # Squares
        for rank in range(8):
            for file in range(8):
                x1 = file * SQUARE_SIZE
                y1 = (7 - rank) * SQUARE_SIZE
                x2 = x1 + SQUARE_SIZE
                y2 = y1 + SQUARE_SIZE
                color = "#f0d9b5" if (rank + file) % 2 == 0 else "#b58863"
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

        # Last move highlight (from/to squares)
        if self.last_move is not None:
            from_sq = self.last_move.from_square
            to_sq = self.last_move.to_square

            fx = chess.square_file(from_sq)
            fr = chess.square_rank(from_sq)
            tx = chess.square_file(to_sq)
            tr = chess.square_rank(to_sq)

            # From = orange outline
            x1 = fx * SQUARE_SIZE
            y1 = (7 - fr) * SQUARE_SIZE
            x2 = x1 + SQUARE_SIZE
            y2 = y1 + SQUARE_SIZE
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#ffb347", width=4)

            # To = blue outline
            x1 = tx * SQUARE_SIZE
            y1 = (7 - tr) * SQUARE_SIZE
            x2 = x1 + SQUARE_SIZE
            y2 = y1 + SQUARE_SIZE
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#4da6ff", width=4)

        # Pieces
        for square, piece in self.board.piece_map().items():
            if self.dragging and square == self.drag_from_square:
                continue
            file = chess.square_file(square)
            rank = chess.square_rank(square)
            x = file * SQUARE_SIZE + SQUARE_SIZE // 2
            y = (7 - rank) * SQUARE_SIZE + SQUARE_SIZE // 2
            symbol = UNICODE_PIECES.get(piece.symbol(), piece.symbol())
            self.canvas.create_text(
                x, y,
                text=symbol,
                font=("Segoe UI Symbol", 40),
            )

    def _draw_dragging_piece(self):
        if not self.dragging or self.drag_piece_symbol is None:
            return
        symbol = UNICODE_PIECES.get(self.drag_piece_symbol, self.drag_piece_symbol)
        self.canvas.create_text(
            self.drag_x, self.drag_y,
            text=symbol,
            font=("Segoe UI Symbol", 40),
        )


def main():
    root = tk.Tk()
    app = PlayVsBotApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
