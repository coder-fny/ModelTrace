"""Find the repeated text stack by structure, independent of model class."""
import re


def discover_layers(model, depth):
    from torch import nn
    candidates = []
    for path, parent in model.named_modules():
        children = list(parent.named_children())
        if len(children) != depth:
            continue
        names, modules = zip(*children)
        sequence = isinstance(parent, (nn.ModuleList, nn.Sequential, nn.ModuleDict))
        numbered = all(re.search(r"\d+$", name) for name in names)
        if not sequence and not numbered:
            continue
        if not any(list(m.children()) for m in modules) and not sequence:
            continue
        ancestry = path.lower().split(".")
        text = any(k in ancestry for k in ("language_model", "text_model", "decoder"))
        other = any(k.startswith(("visual", "vision", "audio", "encoder")) for k in ancestry)
        score = (not other, text, sequence, len(set(map(type, modules))) == 1)
        candidates.append((score, path, modules))
    if not candidates:
        raise ValueError(f"No repeated stack with {depth} layers found")
    best = max(row[0] for row in candidates)
    matches = [(path, modules) for score, path, modules in candidates if score == best]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous decoder stacks: {[p for p, _ in matches]}")
    return matches[0]


def module_roles_by_type(model):
    """Inherit the closest semantic class when a submodule only names a projection."""
    roles = {}
    for path, module in model.named_modules():
        kind = type(module).__name__.lower()
        role = roles.get(path.rpartition(".")[0])
        if "indexer" in kind:
            role = "Indexer"
        elif "compressor" in kind:
            role = "Compressor"
        elif any(part in kind for part in ("linearattention", "gateddeltanet", "gateddeltarule")):
            role = "Linear Attention"
        elif "attention" in kind or kind.endswith("attn"):
            role = "Attention"
        elif kind.endswith(("moe", "moeblock", "experts", "moelayer")):
            # Model and decoder names can contain "Moe" even outside the FFN.
            role = "MoE"
        elif kind.endswith("norm") and not role:
            role = "Norm"
        elif kind.endswith("embedding") and not role:
            role = "Embedding"
        elif kind.endswith(("mlp", "ffn", "feedforward")):
            role = "MLP"
        elif "mamba" in kind and "decoder" not in kind and "model" not in kind:
            role = "State Space"
        if role:
            roles[path] = role
    return roles
