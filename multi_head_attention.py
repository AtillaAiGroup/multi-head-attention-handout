"""Multi-Head Attention from scratch — no dependencies, pure Python 3.

Companion code for the free Persian interactive handout by AtillAI:
https://atillai.ir/store/free/multi-head-attention-handout/

Run it:

    python3 multi_head_attention.py

It prints the attention weights of every head for the classic example
sentence below and writes a heatmap of those exact weights to
``assets/attention-heatmap.svg``.

Everything is deterministic (fixed seed), so every run reproduces the
same numbers that are quoted in the README.
"""

import math
import os
import random

TOKENS = ["The", "animal", "didn't", "cross", "the",
          "street", "because", "it", "was", "tired"]
D_MODEL = 16
N_HEADS = 4
SEED = 42


# ----------------------------------------------------------------------
# Small matrix helpers (lists of lists of floats)
# ----------------------------------------------------------------------
def matmul(a, b):
    """(n x m) @ (m x p) -> (n x p)."""
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols]
            for row in a]


def transpose(a):
    return [list(col) for col in zip(*a)]


def softmax(row, temperature=1.0):
    scaled = [v / temperature for v in row]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def random_matrix(rng, rows, cols, scale=None):
    scale = scale if scale is not None else 1.0 / math.sqrt(cols)
    return [[rng.gauss(0.0, scale) for _ in range(cols)]
            for _ in range(rows)]


# ----------------------------------------------------------------------
# Scaled dot-product attention and multi-head attention
# ----------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, temperature=1.0):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Returns (output, weights); each row of ``weights`` sums to 1.
    """
    d_k = len(k[0])
    scores = matmul(q, transpose(k))
    weights = [softmax([s / math.sqrt(d_k) for s in row], temperature)
               for row in scores]
    return matmul(weights, v), weights


def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, temperature=1.0):
    """Split Q/K/V into ``n_heads`` heads, attend in parallel, mix by W^O.

    Returns (output, head_weights) where ``head_weights[h]`` is the
    (n_tokens x n_tokens) attention matrix of head ``h``.
    """
    d_model = len(x[0])
    assert d_model % n_heads == 0, "d_model must divide by n_heads"
    d_head = d_model // n_heads

    q_full = matmul(x, w_q)
    k_full = matmul(x, w_k)
    v_full = matmul(x, w_v)

    head_outputs, head_weights = [], []
    for h in range(n_heads):
        lo, hi = h * d_head, (h + 1) * d_head
        q = [row[lo:hi] for row in q_full]
        k = [row[lo:hi] for row in k_full]
        v = [row[lo:hi] for row in v_full]
        out, weights = scaled_dot_product_attention(q, k, v, temperature)
        head_outputs.append(out)
        head_weights.append(weights)

    concat = [[value for head in head_outputs for value in head[i]]
              for i in range(len(x))]
    return matmul(concat, w_o), head_weights


def build_example(seed=SEED):
    """Deterministic embeddings + projections for the example sentence.

    The embeddings are seeded random vectors (labelled demo values, not
    trained weights): the point is the mechanics of attention, which
    the interactive handout lets you manipulate live.
    """
    rng = random.Random(seed)
    # Scale 1.4 (rather than 1/sqrt(d)) so the demo heads visibly
    # differ; with unit-scale random embeddings every row is near
    # uniform and there is nothing to see.
    embeddings = random_matrix(rng, len(TOKENS), D_MODEL, scale=1.4)
    # Add sinusoidal positional encoding, as in the original Transformer.
    for pos, row in enumerate(embeddings):
        for i in range(D_MODEL):
            angle = pos / (10000 ** (2 * (i // 2) / D_MODEL))
            row[i] += 0.3 * (math.sin(angle) if i % 2 == 0
                             else math.cos(angle))
    w_q = random_matrix(rng, D_MODEL, D_MODEL)
    w_k = random_matrix(rng, D_MODEL, D_MODEL)
    w_v = random_matrix(rng, D_MODEL, D_MODEL)
    w_o = random_matrix(rng, D_MODEL, D_MODEL)
    return embeddings, w_q, w_k, w_v, w_o


# ----------------------------------------------------------------------
# SVG heatmap of the computed weights (white/orange, AtillAI palette)
# ----------------------------------------------------------------------
def _orange(weight):
    """Map a weight in [0, 1] to a white -> deep-orange fill."""
    stops = [(255, 247, 237), (253, 186, 116), (249, 115, 22),
             (194, 65, 12)]
    t = min(max(weight, 0.0), 1.0) * (len(stops) - 1)
    lo = int(t)
    hi = min(lo + 1, len(stops) - 1)
    frac = t - lo
    rgb = tuple(round(stops[lo][c] + frac * (stops[hi][c] - stops[lo][c]))
                for c in range(3))
    return "rgb(%d,%d,%d)" % rgb


def heatmap_svg(head_weights, tokens=TOKENS):
    """One heatmap panel per head; cell text is the exact weight."""
    n = len(tokens)
    cell, label_w, gap, title_h = 34, 52, 26, 68
    panel_w = label_w + n * cell
    panel_h = title_h + n * cell + 18
    cols = 2
    rows = (len(head_weights) + cols - 1) // cols
    width = cols * panel_w + (cols + 1) * gap
    height = rows * panel_h + (rows + 1) * gap + 34

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d" font-family="Segoe UI, Arial, sans-serif">'
        % (width, height, width, height),
        '<rect width="100%%" height="100%%" fill="#ffffff"/>',
        '<text x="%d" y="26" font-size="17" font-weight="700" '
        'fill="#1c1917">Multi-Head Attention weights — one panel per head'
        '</text>' % gap,
    ]
    for h, weights in enumerate(head_weights):
        ox = gap + (h % cols) * (panel_w + gap)
        oy = 34 + gap + (h // cols) * (panel_h + gap)
        parts.append(
            '<text x="%d" y="%d" font-size="14" font-weight="600" '
            'fill="#c2410c">Head %d</text>' % (ox, oy + 16, h + 1))
        col_labels = []
        for j, tok in enumerate(tokens):  # column (key) labels
            x = ox + label_w + j * cell + cell // 2
            y = oy + title_h - 8
            col_labels.append(
                '<text x="%d" y="%d" font-size="11" fill="#44403c" '
                'text-anchor="end" transform="rotate(-45 %d %d)">%s</text>'
                % (x, y, x, y, tok))
        for i, tok in enumerate(tokens):  # row (query) labels + cells
            y = oy + title_h + i * cell
            parts.append(
                '<text x="%d" y="%d" font-size="10.5" fill="#292524" '
                'text-anchor="end">%s</text>'
                % (ox + label_w - 6, y + cell // 2 + 4, tok))
            for j in range(n):
                w = weights[i][j]
                x = ox + label_w + j * cell
                text_fill = "#ffffff" if w > 0.45 else "#7c2d12"
                parts.append(
                    '<rect x="%d" y="%d" width="%d" height="%d" rx="3" '
                    'fill="%s" stroke="#ffffff" stroke-width="1.5"/>'
                    % (x, y, cell, cell, _orange(w)))
                parts.append(
                    '<text x="%d" y="%d" font-size="9" fill="%s" '
                    'text-anchor="middle">%.2f</text>'
                    % (x + cell // 2, y + cell // 2 + 3, text_fill, w))
        parts.extend(col_labels)  # on top of the cells, never under them
    parts.append(
        '<text x="%d" y="%d" font-size="11" fill="#78716c">Row = query '
        'token, column = key token; each row sums to 1. Generated by '
        'multi_head_attention.py (seed %d) — AtillAI, atillai.ir</text>'
        % (gap, height - 10, SEED))
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    embeddings, w_q, w_k, w_v, w_o = build_example()
    _, head_weights = multi_head_attention(
        embeddings, w_q, w_k, w_v, w_o, N_HEADS)

    print("Sentence:", " ".join(TOKENS))
    print("d_model=%d, heads=%d, d_head=%d, seed=%d\n"
          % (D_MODEL, N_HEADS, D_MODEL // N_HEADS, SEED))
    for h, weights in enumerate(head_weights):
        print("Head %d — what does 'it' attend to?" % (h + 1))
        row = weights[TOKENS.index("it")]
        ranked = sorted(zip(TOKENS, row), key=lambda p: -p[1])
        print("  " + ", ".join("%s %.3f" % (t, w) for t, w in ranked[:4]))
        print("  row sum = %.6f" % sum(row))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "assets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "attention-heatmap.svg")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(heatmap_svg(head_weights))
    print("\nHeatmap written to", out_path)


if __name__ == "__main__":
    main()
