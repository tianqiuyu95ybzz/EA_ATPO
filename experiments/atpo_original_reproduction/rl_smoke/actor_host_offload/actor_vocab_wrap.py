"""Optional Actor-only FSDP units for untied vocabulary matrices."""
from torch.distributed.fsdp.wrap import _or_policy, lambda_auto_wrap_policy
from functools import partial


def split_vocab_policy(model, layer_policy):
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if (
        model.config.tie_word_embeddings or embedding is None or head is None
        or embedding is head or embedding.weight is head.weight
        or not callable(layer_policy)
    ):
        raise ValueError("Separate vocabulary wrapping requires untied weights and a layer policy")
    vocab_units = {embedding, head}
    vocab_policy = partial(lambda_auto_wrap_policy, lambda_fn=vocab_units.__contains__)
    return partial(_or_policy, policies=[layer_policy, vocab_policy])


def unit_layout(model, ranks):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from math import prod

    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, FSDP) or module._handle is None:
            continue
        flat = module._handle.flat_param
        size = prod(flat._unpadded_unsharded_size)
        rows.append({"unit": name.replace("_fsdp_wrapped_module.", "") or "<root>",
                     "params": size, "fp32_reduce_output_bytes": ((size + ranks - 1) // ranks) * 4})
    return rows
