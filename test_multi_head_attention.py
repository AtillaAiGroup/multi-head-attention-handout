"""Tests for multi_head_attention.py — plain asserts, no test framework.

Run either way:

    python3 test_multi_head_attention.py
    python3 -m pytest test_multi_head_attention.py   # if pytest exists
"""

import os

from multi_head_attention import (
    D_MODEL,
    N_HEADS,
    TOKENS,
    build_example,
    heatmap_svg,
    multi_head_attention,
    scaled_dot_product_attention,
    softmax,
)


def test_softmax_sums_to_one():
    row = softmax([1.0, 2.0, 3.0])
    assert abs(sum(row) - 1.0) < 1e-12
    assert row[2] > row[1] > row[0]


def test_temperature_sharpens():
    cold = softmax([1.0, 2.0, 3.0], temperature=0.5)
    hot = softmax([1.0, 2.0, 3.0], temperature=2.0)
    assert cold[2] > hot[2]  # lower temperature -> sharper distribution


def test_attention_rows_sum_to_one():
    embeddings, w_q, w_k, w_v, w_o = build_example()
    output, head_weights = multi_head_attention(
        embeddings, w_q, w_k, w_v, w_o, N_HEADS)
    assert len(head_weights) == N_HEADS
    for weights in head_weights:
        assert len(weights) == len(TOKENS)
        for row in weights:
            assert len(row) == len(TOKENS)
            assert abs(sum(row) - 1.0) < 1e-9
            assert all(0.0 <= w <= 1.0 for w in row)
    assert len(output) == len(TOKENS)
    assert all(len(row) == D_MODEL for row in output)


def test_single_head_matches_scaled_dot_product():
    q = [[1.0, 0.0], [0.0, 1.0]]
    k = [[1.0, 0.0], [0.0, 1.0]]
    v = [[10.0, 0.0], [0.0, 20.0]]
    output, weights = scaled_dot_product_attention(q, k, v)
    # Each query matches its own key best, so the diagonal dominates.
    assert weights[0][0] > weights[0][1]
    assert weights[1][1] > weights[1][0]
    assert output[0][0] > output[0][1]


def test_deterministic_seed():
    first = build_example()
    second = build_example()
    assert first == second


def test_heatmap_svg_is_written_and_labelled():
    embeddings, w_q, w_k, w_v, w_o = build_example()
    _, head_weights = multi_head_attention(
        embeddings, w_q, w_k, w_v, w_o, N_HEADS)
    svg = heatmap_svg(head_weights)
    assert svg.startswith("<svg")
    assert "Head 1" in svg and "Head %d" % N_HEADS in svg
    assert "animal" in svg and "tired" in svg
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_test_heatmap.svg")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)
        assert os.path.getsize(path) > 1000
    finally:
        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("\n%d tests passed." % len(tests))
