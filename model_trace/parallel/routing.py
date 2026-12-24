"""Cyclic expert routing for a single logical rank."""


def routing(experts, k, ep, tokens, rank):
    if not 0 <= rank < ep or experts % ep or not 0 < k <= experts or tokens < 1:
        raise ValueError("Require 0 <= rank < EP, experts divisible by EP, valid top-k and positive tokens")
    # Cyclic expert assignment, striped over ranks. Adjacent tokens rotate
    # through the full set of experts, without duplicate experts per token.
    local = experts // ep
    counts = [0] * local
    sends = [0] * ep
    receives = [0] * ep
    for src in range(ep):
        for i in range(tokens * k):
            slot = (src * tokens * k + i) % experts
            dst, index = slot % ep, slot // ep
            if src == rank:
                sends[dst] += 1
            if dst == rank:
                receives[src] += 1
                counts[index] += 1
    return dict(expert_tokens=counts, send=sends, receive=receives)
