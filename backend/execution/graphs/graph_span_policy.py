"""One bounded graph span, with no extra graph pools or weight relocation."""


def choose_span(eligible, *, maximum=2, preserve_last=True):
    """Longest contiguous native span; never consume the optimized final block."""
    end = max(0, len(eligible) - int(preserve_last))
    best = None
    for start in range(end):
        stop = start
        while stop < min(end, start + maximum) and eligible[stop]:
            stop += 1
        if stop > start and (best is None or stop - start > best[1] - best[0]):
            best = start, stop
            if stop - start == maximum:
                break
    return best


def enough_graph_memory(free, graph_budget, activation_margin, transfer_budget, *, captured=False):
    # Live driver memory already excludes allocations owned by a replayable
    # graph. Reserve prefetch space before capture, not twice after capture.
    if min(free, graph_budget, activation_margin, transfer_budget) < 0:
        return False
    return free >= activation_margin + (0 if captured else graph_budget + transfer_budget)


def graph_span_limit(free, graph_budget, activation_margin, transfer_budget):
    """A third block needs an extra pool-sized cushion, not a larger pool."""
    return 3 if enough_graph_memory(free, 2 * graph_budget, activation_margin, transfer_budget) else 2


def span_replay_prefetch(span, captured):
    # A graph capture may synchronize the device. Only overlap new transfers
    # with actual replay; keep the ordinary preceding/following stages intact.
    return span[1] - 1 if span is not None and captured else None
