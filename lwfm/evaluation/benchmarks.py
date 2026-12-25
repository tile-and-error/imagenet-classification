import logging
import math
import statistics
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from copy import deepcopy
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

logger = logging.getLogger(__name__)


@contextmanager
def _mha_fast_path_off() -> Generator[None]:
    """nn.MultiheadAttention's fused kernel hides its FLOPs, and only some models
    can use it (e.g. an even number of heads), so it would skew comparisons."""
    was_enabled = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(was_enabled)


@_mha_fast_path_off()
@torch.inference_mode()
def inference_cost(
    model: nn.Module,
    example: Tensor,
    *,
    batch_sizes: Sequence[int] = tuple(2**i for i in range(11)),
    weight_bits: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Costs of a copy of `model` in eval mode, on the device and in the precision
    given. Only the first image of `example` is used, repeated to fill a batch.

    params_m                 parameters, including those packed in int8 layers
    size_mb                  parameters and saved buffers at their bit widths
    gflops                   for one image, 2 per multiply-add. Of torch's int8
                             kernels, only linear and conv2d (also with a fused
                             ReLU) are counted; others, e.g. conv1d, conv3d and
                             matmul, silently count 0
    latency_ms_median, _p95  for a batch of one
    throughput_img_s         at throughput_batch, the smallest of `batch_sizes`
                             (ascending) within 2% of the fastest. On CUDA only,
                             the search stops at a size that does not fit in
                             memory; if none fits, this and the next two are absent
    throughput_batch
    throughput_spread        (max - min) / median of 5 timings
    peak_mem_mb_b1, _b64, _best
                             on CUDA only, the most memory this model adds during a
                             forward (weights, inputs, activations) at batch 1, 64
                             and throughput_batch. Other models on the GPU are not
                             counted. Absent if the batch does not fit

    `weight_bits` gives the width of tensors stored wider than they would be deployed,
    by their name in `model.state_dict()`, e.g. 4 for a fake-quantised int4 weight.

    Call `prune.remove` on a pruned model first, as its float mask doubles `size_mb`
    and applying it is timed. `size_mb` never reflects sparsity, as zeros count like any
    weight, so derive the sparse size from the sparsity.

    The search over `batch_sizes` can take minutes for a real model on a CPU. Fewer
    sizes shorten it, and `()` skips it, leaving out throughput and peak_mem_mb_best.

    The device, dtypes and throughput at each batch size are logged at level INFO."""
    device = example.device
    on_cuda = device.type == "cuda"
    allocated_before = torch.cuda.memory_allocated(device) if on_cuda else 0
    with _CopyNonLeafTensors():
        model = deepcopy(model)
    # Frozen, as FlopCounterMode fails in inference mode on a module whose input
    # requires grad, which a parametrization's is
    model.eval().requires_grad_(False).to(device)
    image = example[:1]

    cost = _params_and_size(model, {} if weight_bits is None else weight_bits)
    # The math kernel is made of operations the counter knows; fused ones may count 0
    with (
        sdpa_kernel(SDPBackend.MATH),
        FlopCounterMode(display=False, custom_mapping=EXTRA_FLOPS) as flops,
    ):
        model(image)
    cost["gflops"] = flops.get_total_flops() / 1e9

    _seconds(model, image, passes=10)  # warm-up for caches and kernel choice
    times = sorted(_seconds(model, image, passes=1) for _ in range(50))
    cost["latency_ms_median"] = 1e3 * statistics.median(times)
    cost["latency_ms_p95"] = 1e3 * times[int(0.95 * (len(times) - 1))]

    memory_batches = {"b1": 1, "b64": 64}
    best_batch = _best_batch_size(model, image, batch_sizes)
    if best_batch is not None:
        memory_batches["best"] = best_batch
        # Timed again, as the maximum of noisy values is biased upwards
        speeds = _images_per_s(model, image, best_batch, windows=5, window_s=0.5)
        median = statistics.median(speeds)
        cost["throughput_img_s"] = median
        cost["throughput_batch"] = best_batch
        cost["throughput_spread"] = (max(speeds) - min(speeds)) / median

    if on_cuda:
        for name, size in memory_batches.items():
            with suppress(torch.OutOfMemoryError):
                peak = _peak_bytes(model, image, size) - allocated_before
                cost[f"peak_mem_mb_{name}"] = peak / 1e6
    return cost


class _CopyNonLeafTensors(TorchFunctionMode):
    """Lets deepcopy copy tensors that a training forward left on a module, such as a
    pruned weight or cached features, which it refuses by default."""

    def __torch_function__[T](
        self,
        func: Callable[..., T],
        types: Sequence[type],
        args: tuple[Tensor, ...] = (),
        kwargs: Mapping[str, bool | torch.dtype | torch.memory_format] | None = None,
    ) -> T | Tensor:
        if func is Tensor.__deepcopy__ and not args[0].is_leaf:
            return args[0].detach().clone()
        return func(*args, **({} if kwargs is None else kwargs))


def weight_dtypes(model: nn.Module) -> list[str]:
    """The dtypes of the parameters, including those packed in int8 layers, e.g.
    `["float32", "qint8"]`."""
    weights = _weights(model, _saved_tensors(model)).values()
    return sorted({str(weight.dtype).removeprefix("torch.") for weight in weights})


def _saved_tensors(model: nn.Module) -> dict[str, Tensor]:
    tensors: dict[str, Tensor] = {}
    for name, value in model.state_dict(keep_vars=True).items():
        if isinstance(value, Tensor):
            tensors[name] = value
        elif isinstance(value, tuple):  # an int8 linear layer's (weight, bias)
            parts = {f"{name}.{i}": part for i, part in enumerate(value)}
            tensors |= {k: part for k, part in parts.items() if part is not None}
    return tensors


def _weights(model: nn.Module, tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Those of the model's saved `tensors` that are parameters."""
    buffers = {name for name, _ in model.named_buffers(remove_duplicate=False)}
    return {
        name: tensor
        for name, tensor in tensors.items()
        if name not in buffers
        # int8 layers save scale and zero_point beside the weights, as plain tensors
        and (
            isinstance(tensor, nn.Parameter)
            or not name.endswith(("scale", "zero_point"))
        )
    }


def _params_and_size(
    model: nn.Module, weight_bits: Mapping[str, int]
) -> dict[str, float]:
    tensors = _saved_tensors(model)
    unknown = sorted(weight_bits.keys() - tensors.keys())
    if len(unknown) > 0:
        raise ValueError(f"weight_bits: {unknown} not in {sorted(tensors)}")

    # By id, so that tied weights count once
    params = {id(t): t.numel() for t in _weights(model, tensors).values()}
    bits: dict[int, int] = {}
    for name, tensor in tensors.items():
        size = tensor.numel() * weight_bits.get(name, 8 * tensor.element_size())
        bits[id(tensor)] = min(size, bits.get(id(tensor), size))
    dtypes = sorted({str(tensor.dtype) for tensor in tensors.values()})
    logger.info("inference_cost: weights and buffers in %s", ", ".join(dtypes))
    return {"params_m": sum(params.values()) / 1e6, "size_mb": sum(bits.values()) / 8e6}


class _PackedWeights(Protocol):
    def unpack(self) -> tuple[Tensor, Tensor | None]: ...


def _int8_flops(
    _input_shape: torch.Size,
    packed: _PackedWeights,
    *_settings: float,
    out_shape: torch.Size,
) -> int:
    weight, _ = packed.unpack()  # [out, in / groups, *kernel]
    return 2 * math.prod(out_shape) * weight[0].numel()


def _mps_attention_flops(
    query_shape: torch.Size,
    key_shape: torch.Size,
    value_shape: torch.Size,
    *_settings: float,
    out_shape: tuple[torch.Size, ...],
    **_options: float,
) -> int:
    return sdpa_flop_count(query_shape, key_shape, value_shape)


# Operations that torch counts as 0
EXTRA_FLOPS: dict[Callable[..., Tensor], Callable[..., int]] = {
    torch.ops.quantized.linear: _int8_flops,
    torch.ops.quantized.linear_relu: _int8_flops,
    torch.ops.quantized.linear_dynamic: _int8_flops,
    torch.ops.quantized.linear_relu_dynamic: _int8_flops,
    torch.ops.quantized.conv2d: _int8_flops,
    torch.ops.quantized.conv2d_relu: _int8_flops,
    # Used on MPS whichever attention kernel is asked for
    torch.ops.aten._scaled_dot_product_attention_math_for_mps: _mps_attention_flops,
}


def _seconds(model: nn.Module, batch: Tensor, *, passes: int) -> float:
    sync = {
        "cuda": lambda: torch.cuda.synchronize(batch.device),
        "mps": torch.mps.synchronize,
    }.get(batch.device.type, lambda: None)
    sync()
    start = time.perf_counter()
    for _ in range(passes):
        model(batch)
    sync()  # GPU work is asynchronous; wait before stopping the clock
    return time.perf_counter() - start


def _images_per_s(
    model: nn.Module, image: Tensor, batch_size: int, *, windows: int, window_s: float
) -> list[float]:
    """Speeds over `windows` runs of about `window_s` seconds each."""
    batch = image.repeat_interleave(batch_size, dim=0)
    _seconds(model, batch, passes=2)  # warm-up, as kernel choice can depend on shape
    passes = math.ceil(window_s / _seconds(model, batch, passes=1))
    return [
        batch_size * passes / _seconds(model, batch, passes=passes)
        for _ in range(windows)
    ]


def _best_batch_size(
    model: nn.Module, image: Tensor, batch_sizes: Sequence[int]
) -> int | None:
    speeds: dict[int, float] = {}
    for size in batch_sizes:
        try:
            windows = _images_per_s(model, image, size, windows=3, window_s=0.05)
        except torch.OutOfMemoryError:
            break
        speeds[size] = statistics.median(windows)
        if max(list(speeds.values())[-2:]) < 0.95 * max(speeds.values()):
            break  # two sizes in a row were slower
    torch.cuda.empty_cache()  # does nothing without CUDA
    logger.info(
        "inference_cost: images/s by batch size on %s: %s", image.device, speeds
    )
    if len(speeds) == 0:
        return None
    fastest = max(speeds.values())
    return min(size for size, speed in speeds.items() if speed >= 0.98 * fastest)


def _peak_bytes(model: nn.Module, image: Tensor, batch_size: int) -> int:
    """The most CUDA memory allocated during a forward, by anything in the process."""
    batch = image.repeat_interleave(batch_size, dim=0)
    _seconds(model, batch, passes=3)  # buffers and kernels created on first use
    torch.cuda.reset_peak_memory_stats(batch.device)
    _seconds(model, batch, passes=1)
    return torch.cuda.max_memory_allocated(batch.device)
