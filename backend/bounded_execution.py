"""Bounded native inference workspaces; new GEMM shapes remain experimental."""
import torch
import torch.nn.functional as F


def delta_triangular_inverse(strict_lower):
    """I + A + A^2 + ... for a strictly lower triangular A."""
    eye = torch.eye(strict_lower.shape[-1], dtype=strict_lower.dtype, device=strict_lower.device)
    return torch.linalg.solve_triangular(-strict_lower, eye.expand_as(strict_lower),
                                         upper=False, unitriangular=True)


def bounded_delta_rule(rule, query, key, value, g, beta, *, chunk_size=64,
                       chunks_per_group=2, initial_state=None, output_final_state=False):
    """Retain only a fixed number of original chunks and the recurrent state."""
    step = chunk_size * chunks_per_group
    out = query.new_empty((*query.shape[:-1], value.shape[-1]))
    state = initial_state
    for start in range(0, query.shape[1], step):
        stop = min(start + step, query.shape[1])
        part, state = rule(query[:, start:stop], key[:, start:stop], value[:, start:stop],
                           g[:, start:stop], beta[:, start:stop], chunk_size=chunk_size,
                           initial_state=state, output_final_state=True, triangular=True)
        out[:, start:stop].copy_(part)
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
    from backend.operations import ForgeOperations
    from backend.sampling.invariant_cache import cache_dependencies_safe
    layers = (module.gate_proj, module.up_proj, module.down_proj)
    if (type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2 or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or not cache_dependencies_safe(module)
            or any(type(layer) not in (ForgeOperations.Linear, torch.nn.Linear)
                   or layer.bias is not None or type(layer.weight) is not torch.nn.Parameter
                   or layer.weight.device != x.device or layer.weight.dtype != x.dtype
                   or not layer.weight.is_contiguous() or getattr(layer, "weight_function", None)
                   or getattr(layer, "bias_function", None) or getattr(layer, "weight_scale", None) is not None
                   or getattr(layer, "forge_force_cast_weights", False)
                   or type(layer) is ForgeOperations.Linear and getattr(layer.forward, "__func__", None)
                      is not ForgeOperations.Linear._forge_native_forward for layer in layers)):
        return None
    count = x.numel() // x.shape[-1]
    rows = max(1, 16 * 1024**2 // max(1, layers[0].out_features * x.element_size() * 3))
    if count <= rows or count < 64:
        return None
    return resident_mlp(x, *(layer.weight for layer in layers), module.activation, rows)


def lora_residual_tiles(output, hidden, up, scale, rows):
    """Own a new output; preserve separate GEMM, scale, cast and addition."""
    out = output.clone()
    flat = out.reshape(-1, out.shape[-1])
    source = hidden.reshape(-1, hidden.shape[-1])
    for start in range(0, flat.shape[0], rows):
        stop = min(start + rows, flat.shape[0])
        delta = F.linear(source[start:stop], up)
        if scale != 1:
            delta.mul_(scale)
        flat[start:stop].add_(delta.to(dtype=out.dtype))
    return out


def try_bounded_lora(output, hidden, up, scale):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments") or not output.is_cuda
            or not all(type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_contiguous()
                       and t.device == output.device and t.dtype == output.dtype for t in (output, hidden, up))
            or output.ndim < 2 or hidden.shape[:-1] != output.shape[:-1] or up.ndim != 2
            or tuple(up.shape) != (output.shape[-1], hidden.shape[-1])
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(output.device.type)):
        return None
    count = output.numel() // output.shape[-1]
    rows = max(1, 16 * 1024**2 // max(1, output.shape[-1] * output.element_size() * 2))
    if count <= rows:
        return None
    return lora_residual_tiles(output, hidden, up, scale, rows)
