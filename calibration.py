"""Model-independent, bounded calibration sampling.

All samples are chosen before loading either model.  An anchor is a whitespace
word position, not a model-specific token index. Both models receive the exact
same text and anchor order.
"""

def anchor_count(sentences):
    return sum(len(text.split()) for text in sentences)


def bounded_prefix(sentences, limit, max_line_words):
    """Select at most limit word positions, clipping long lines and final line.

    Input order is determined by the experiment's seeded shuffle. Clipping is
    deterministic and keeps a whole-word prefix, identical for both models.
    """
    if limit < 0 or max_line_words < 1:
        raise ValueError("invalid calibration anchor or line-word limit")
    out = []
    remaining = limit
    for text in sentences:
        if remaining == 0:
            break
        words = text.split()[:min(remaining, max_line_words)]
        if not words:
            continue
        out.append(" ".join(words))
        remaining -= len(words)
    return out


def calibration_samples(sentences, max_lines, fit_anchors, held_anchors,
                        grid_anchors, max_line_words):
    """Split by line FIRST, then bound each split independently.

    The CKA diagnostic uses a smaller subset of held-out lines. No fit line
    can enter either held-out sample. The caller must seed/shuffle the input.
    """
    if max_lines < 2 or fit_anchors < 2 or held_anchors < 2:
        raise ValueError("need at least two lines, fit anchors and held-out anchors")
    if grid_anchors < 0 or grid_anchors == 1:
        raise ValueError("grid anchors must be zero (disabled) or at least two")
    if max_line_words < 1:
        raise ValueError("max-line-words must be positive")
    selected = list(sentences[:max_lines])
    if len(selected) < 2:
        raise ValueError("need at least two clean calibration lines")
    split = min(len(selected) - 1, max(1, len(selected) * 3 // 4))
    raw_fit, raw_held = selected[:split], selected[split:]
    fit = bounded_prefix(raw_fit, fit_anchors, max_line_words)
    held = bounded_prefix(raw_held, held_anchors, max_line_words)
    grid = bounded_prefix(held, grid_anchors, max_line_words)
    if anchor_count(fit) < 2 or anchor_count(held) < 2:
        raise ValueError("too few clean calibration word positions after limiting")
    if grid_anchors and anchor_count(grid) < 2:
        raise ValueError("too few held-out positions for CKA")
    return fit, held, grid, {
        "available_fit_lines": len(raw_fit),
        "available_held_lines": len(raw_held),
        "available_fit_anchors": anchor_count(raw_fit),
        "available_held_anchors": anchor_count(raw_held),
        "fit_lines": len(fit), "held_lines": len(held), "grid_lines": len(grid),
        "anchors": anchor_count(fit), "held_anchors": anchor_count(held),
        "grid_anchors": anchor_count(grid),
    }


def capture_mib(anchors, blocks, width):
    """Size of the float32 CPU capture matrices only (not model/SVD scratch)."""
    return anchors * blocks * width * 4 / 1024**2
