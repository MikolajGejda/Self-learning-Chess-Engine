"""Alpha-beta that counts material: tactical check during play, and test opponent.
Not used in training - the network still learns on its own."""
import chess

MATE = 100_000
VALUE = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320,
         chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material(board):
    """Material balance from the perspective of the side to move."""
    us, them = board.occupied_co[board.turn], board.occupied_co[not board.turn]
    score = 0
    for bb, value in ((board.pawns, 100), (board.knights, 300), (board.bishops, 320),
                      (board.rooks, 500), (board.queens, 900)):
        score += value * ((bb & us).bit_count() - (bb & them).bit_count())
    return score


def order(board, move):
    """Captures of the most valuable piece by the cheapest one and promotions first - more cutoffs."""
    score = VALUE[move.promotion] if move.promotion else 0
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square) or chess.PAWN      # en passant capture
        score += 10 * VALUE[victim] - VALUE[board.piece_type_at(move.from_square)] + 10_000
    return score


def search(board, depth, alpha, beta, ply=1):
    check = board.is_check()
    if ply >= 10:          # limit on long exchanges so that the check does not take too long
        return material(board)
    if board.halfmove_clock >= 100 or board.is_insufficient_material() or board.is_repetition(2):
        return 0
    quiet = depth <= 0 and not check        # at the end only captures are searched
    if quiet:
        if not any(board.generate_legal_moves()):
            return 0
        best = material(board)
        if best >= beta:
            return best
        alpha = max(alpha, best)
        moves = [m for m in board.generate_legal_moves() if board.is_capture(m) or m.promotion]
    else:
        best = -MATE
        moves = list(board.generate_legal_moves())
        if not moves:
            return -MATE + ply if check else 0
    moves.sort(key=lambda m: order(board, m), reverse=True)
    for move in moves:
        board.push(move)
        score = -search(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best


def move_score(board, move, depth, floor=-MATE):
    """Score of a move; a result <= floor only means 'no better than floor'."""
    board.push(move)
    score = -search(board, depth - 1, -MATE, -floor)
    board.pop()
    return score


def safe_move(board, ranked, depth=3, margin=50):
    """ranked: moves ordered by the bot's preference. Returns the first one
    that does not lose material (beyond margin) relative to the best move."""
    best, scores = -MATE, []
    for move in ranked:
        floor = max(-MATE, best - margin - 1)
        score = move_score(board, move, depth, floor)
        scores.append(score)
        best = max(best, score)
    if best > MATE - 100:                    # there is a mate - take the fastest
        return ranked[scores.index(best)]
    return next(m for m, s in zip(ranked, scores) if s >= best - margin)


def best_move(board, depth=2):
    """Move of the test opponent."""
    best, choice = -MATE - 1, None
    for move in sorted(board.legal_moves, key=lambda m: order(board, m), reverse=True):
        score = move_score(board, move, depth, max(-MATE, best))
        if score > best:
            best, choice = score, move
    return choice
