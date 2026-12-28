"""Finds prompt-lookup drafts and verifies them against greedy predictions."""


def lookup_draft(history: list[int], limit: int) -> list[int]:
    """Use the continuation of the latest earlier match for the current suffix."""
    if limit <= 0:
        return []
    for width in range(min(4, len(history) - 1), 1, -1):
        suffix = history[-width:]
        for end in range(len(history) - 1, width - 1, -1):
            if history[end - width : end] == suffix:
                return history[end : end + limit]
    return []


def verified_tokens(draft: list[int], predictions: list[int]) -> tuple[list[int], int]:
    """Keep consecutive matches, then emit the target's correction or bonus."""
    for index, token in enumerate(draft):
        if token != predictions[index]:
            return predictions[: index + 1], index
    return predictions[: len(draft) + 1], len(draft)
