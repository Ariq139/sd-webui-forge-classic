"""Bounded native inference workspaces; new GEMM shapes remain experimental."""
import torch
import torch.nn.functional as F


def delta_triangular_inverse(strict_lower):
    """I + A + A^2 + ... for a strictly lower triangular A."""
    eye = torch.eye(strict_lower.shape[-1], dtype=strict_lower.dtype, device=strict_lower.device)
    return torch.linalg.solve_triangular(-strict_lower, eye.expand_as(strict_lower),
                                         upper = False, unitriangular=True)


def bounded_delta_rule(rule, query, key, value, g, beta, *, chunk_size=64,
                       chunks_per_group = 2, initial_state=None, output_final_state=False):
    """Retain only a fixed number of original chunks and the recurrent state."""
    step = chunk_size * chunks_per_group
    if query.shape[2] != key.shape[2] or value.shape[2] % query.shape[2]:
        raise ValueError("Invalid gated-delta head grouping")
    repeat = value.shape[2] // query.shape[2]
    out = query.new_empty((*value.shape[:-1], value.shape[-1]))
    state = initial_state
    for start in range(0, query.shape[1], step):
        stop = min(start + step, query.shape[1])
        q, k = query[:, start:stop], key[:, start:stop]
        if repeat != 1:
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)
        part, state = rule(q, k, value[:, start:stop],
                           g[:, start:stop], beta[:, start:stop], chunk_size=chunk_size,
                           initial_state = state, output_final_state=True, triangular=True)
        out[:, start:stop].copy_(part)
        del part, q, k
    return out, state if output_final_state else None


def delta_admitted(module, query):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return (single_gpu_flag("remaining_experiments") and type(query) is torch.Tensor
            and query.is_cuda and query.shape[1] > 128
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.is_autocast_enabled(query.device.type) and cache_dependencies_safe(module))


def resident_mlp(x, gate, up, down, activation, rows):
    """Keep the three resident matrices stationary, tile only token activations."""
    flat = x.reshape(-1, x.shape[-1])
    out = x.new_empty((flat.shape[0], down.shape[0]))
    for start in range(0, flat.shape[0], rows):
        stop = min(start + rows, flat.shape[0])
        piece = flat[start:stop]
        intermediate = activation(F.linear(piece, gate))
        intermediate.mul_(F.linear(piece, up))
        out[start:stop].copy_(F.linear(intermediate, down))
    return out.reshape(*x.shape[:-1], down.shape[0])


def try_resident_mlp(module, x):
    from backend.operations import ForgeOperations, _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, weights_manual_cast
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.memory.transfer.weight_prefetch import prefetch_active
    layers = (module.gate_proj, module.up_proj, module.down_proj)
    if (type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2 or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or not cache_dependencies_safe(module) or prefetch_active()
            or F.linear is not _NATIVE_TORCH_LINEAR or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or any(type(layer) not in (ForgeOperations.Linear, torch.nn.Linear)
                   or layer.bias is not None or type(layer.weight) is not torch.nn.Parameter
                   or (layer.weight.device != x.device and
                       (layer.weight.device.type != "cpu" or type(layer) is not ForgeOperations.Linear
                        or not layer.parameters_manual_cast))
                   or layer.weight.dtype != x.dtype
                   or not layer.weight.is_contiguous() or getattr(layer, "weight_function", None)
                   or getattr(layer, "bias_function", None) or getattr(layer, "weight_scale", None) is not None
                   or getattr(layer, "forge_force_cast_weights", False)
                   or type(layer) is ForgeOperations.Linear and getattr(layer.forward, "__func__", None)
                      is not ForgeOperations.Linear._forge_native_forward for layer in layers)):
        return None
    count = x.numel() // x.shape[-1]
    if count < 64:
        return None
    weights = tuple(layer.weight for layer in layers)
    # Tiling is a memory fallback, not a replacement for an admitted
    # full-size GEMM. This also avoids repeated small dispatches in batches.
    from backend import memory_management
    from backend.memory.pressure.optional_memory_policy import use_bounded_workspace
    intermediate_bytes = count * layers[0].out_features * x.element_size()
    result_bytes = count * layers[-1].out_features * x.element_size()
    transfer_bytes = max(w.numel() * w.element_size() if w.device != x.device else 0 for w in weights)
    resident = all(w.device == x.device for w in weights)
    native = transfer_bytes + 3 * intermediate_bytes + result_bytes
    fixed = transfer_bytes + result_bytes + (0 if resident else intermediate_bytes)
    from backend.execution.workspace.compute_capacity import pressure_rows
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    margin = 384 * 1024**2
    if cuda_free_bytes(x.device) >= native + margin:
        return None
    rows = pressure_rows(count, native, fixed, 3 * layers[0].out_features * x.element_size(),
                         memory_management.get_free_memory(x.device), margin)
    if not rows:
        return None
    try:
        if resident:
            return resident_mlp(x, *weights, module.activation, rows)
        return stationary_offloaded_mlp(x, *weights, module.activation, rows)
    except torch.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
    memory_management.soft_empty_cache(force=True)
    return None


def stationary_offloaded_mlp(x, gate, up, down, activation, rows, *, stage=None):
    """Stage each read-only dense matrix once; tile its token-axis work."""
    if stage is None:
        stage = lambda weight: weight.to(device=x.device)
    flat = x.reshape(-1, x.shape[-1])
    count = flat.shape[0]
    hidden = x.new_empty((count, gate.shape[0]))
    weight = stage(gate)
    for start in range(0, count, rows):
        stop = min(start + rows, count)
        hidden[start:stop].copy_(activation(F.linear(flat[start:stop], weight)))
    del weight
    weight = stage(up)
    for start in range(0, count, rows):
        stop = min(start + rows, count)
        hidden[start:stop].mul_(F.linear(flat[start:stop], weight))
    del weight
    weight = stage(down)
    out = x.new_empty((count, down.shape[0]))
    for start in range(0, count, rows):
        stop = min(start + rows, count)
        out[start:stop].copy_(F.linear(hidden[start:stop], weight))
    return out.reshape(*x.shape[:-1], down.shape[0])


def normalize_owned_tiles(value, norm, rows):
    """Overwrite an exclusively owned intermediate with tokenwise normalization."""
    flat = value.view(-1, value.shape[-1])
    for start in range(0, flat.shape[0], rows):
        piece = flat[start:start + rows]
        piece.copy_(norm(piece))
    return value


def try_owned_intermediate_norm(value, norm):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.operations import ForgeOperations
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if (not single_gpu_flag("remaining_experiments")
            or type(value) is not torch.Tensor or not value.is_cuda or not value.is_contiguous()
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(value.device.type)
            or type(norm) not in (ForgeOperations.RMSNorm, torch.nn.RMSNorm)
            or norm.weight is None or type(norm.weight) is not torch.nn.Parameter
            or tuple(norm.normalized_shape) != (value.shape[-1],)
            or norm.weight.dtype != value.dtype
            or norm.weight.device != value.device
            or getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None)
            or getattr(norm, "weight_scale", None) is not None
            or getattr(norm, "forge_force_cast_weights", False)
            or not cache_dependencies_safe(norm)
            or (type(norm) is ForgeOperations.RMSNorm
                and getattr(norm.forward, "__func__", None) is not ForgeOperations.RMSNorm._forge_native_forward)):
        return None
    from backend import memory_management as mm
    from backend.execution.workspace.compute_capacity import pressure_rows
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    native = value.numel() * value.element_size()
    margin = 384 * 1024**2
    if cuda_free_bytes(value.device) >= native + margin:
        return None
    rows = pressure_rows(value.numel() // value.shape[-1], native, 0,
                         value.shape[-1] * value.element_size(), mm.get_free_memory(value.device),
                         margin, min_savings=0)
    if not rows:
        return None
    return normalize_owned_tiles(value, norm, rows)


def lora_residual_tiles(output, hidden, up, scale, rows, *, owned_output=False):
    """Preserve GEMM, scale, cast and addition; write only an owned output."""
    out = output if owned_output else output.clone()
    flat = out.reshape(-1, out.shape[-1])
    source = hidden.reshape(-1, hidden.shape[-1])
    for start in range(0, flat.shape[0], rows):
        stop = min(start + rows, flat.shape[0])
        delta = F.linear(source[start:stop], up)
        if scale != 1:
            delta.mul_(scale)
        flat[start:stop].add_(delta.to(dtype=out.dtype))
    return out


def try_bounded_lora(output, hidden, up, scale, *, owned_output=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    enabled = (single_gpu_flag("remaining_experiments")
               or batch_guard_active() and single_gpu_flag("memory_safeguards"))
    if (not enabled or not output.is_cuda
            or not all(type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_contiguous()
                       and t.device == output.device and t.dtype == output.dtype for t in (output, hidden, up))
            or output.ndim < 2 or hidden.shape[:-1] != output.shape[:-1] or up.ndim != 2
            or tuple(up.shape) != (output.shape[-1], hidden.shape[-1])
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(output.device.type)):
        return None
    count = output.numel() // output.shape[-1]
    row_bytes = max(1, output.shape[-1] * output.element_size() * 2)
    from backend.execution.workspace.compute_capacity import device_compute_capacity, affordable_rows
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    capacity = device_compute_capacity(output.device, (64 if owned_output else 16) * 1024**2)
    if batch_guard_active():
        from backend.execution.workspace.batch_runtime import batch_optional_allowance
        budget = batch_optional_allowance(output.device, capacity)
    else:
        budget = max(0, min(capacity, cuda_free_bytes(output.device) - 512 * 1024**2))
    if not owned_output:
        budget -= output.numel() * output.element_size()
    if count * row_bytes <= budget:
        return None
    rows = affordable_rows(count, row_bytes, budget)
    if not rows:
        return None
    return lora_residual_tiles(output, hidden, up, scale, rows, owned_output=owned_output)


def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, *, triangular=False):
    initial_dtype = query.dtype
    query = F.normalize(query, dim=-1)
    key = F.normalize(key, dim=-1)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    if triangular:
        attn = delta_triangular_inverse(attn)
    else:
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value) if initial_state is None else initial_state.to(value)
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = last_recurrent_state * g[:, :, i, -1, None, None].exp() + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
