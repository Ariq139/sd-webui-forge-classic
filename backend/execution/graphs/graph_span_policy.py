"""One bounded graph span, with no extra graph pools or weight relocation."""


def choose_span(eligible, *, maximum=None, preserve_last=True):
    """Longest contiguous native span; preserve the optimized final block."""
    end = max(0, len(eligible) - int(preserve_last))
    maximum = end if maximum is None else min(end, maximum)
    if maximum <= 0:
        return None
    best, start = None, 0
    for i in range(end):
        if not eligible[i]:
            start = i + 1
            continue
        if best is None or i + 1 - start > best[1] - best[0]:
            best = start, i + 1
            if i + 1 - start >= maximum:
                break
    return best


def enough_graph_memory(free, graph_budget, activation_margin, transfer_budget, *, captured=False):
    # Live driver memory already excludes allocations owned by a replayable
    # graph. Reserve prefetch space before capture, not twice after capture.
    if min(free, graph_budget, activation_margin, transfer_budget) < 0:
        return False
    return free >= activation_margin + (0 if captured else graph_budget + transfer_budget)


def graph_span_limit(free, graph_budget, activation_margin, transfer_budget, *, maximum=None, baseline=2):
    """One graph pool plus a pool-sized cushion per additional stage.

    The existing single/two-block baselines are preserved. Warmup and
    capture still independently verify the actual allocation ceiling.
    """
    if graph_budget <= 0 or not enough_graph_memory(free, graph_budget, activation_margin, transfer_budget):
        return 0
    spare = free - activation_margin - transfer_budget - graph_budget
    count = baseline + spare // graph_budget
    return int(count if maximum is None else min(count, max(0, maximum)))


def span_replay_prefetch(span, captured):
    # A graph capture may synchronize the device. Only overlap new transfers
    # with actual replay; keep the ordinary preceding/following stages intact.
    return span[1] - 1 if span is not None and captured else None
