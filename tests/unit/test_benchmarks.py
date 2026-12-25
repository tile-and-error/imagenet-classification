import copy

import pytest
import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize, prune
from torchvision.models.vision_transformer import VisionTransformer

from lwfm.evaluation.benchmarks import inference_cost, weight_dtypes

AVAILABLE = {"cuda": torch.cuda.is_available(), "mps": torch.mps.is_available()}
DEVICES = ["cpu", *(name for name, available in AVAILABLE.items() if available)]


@pytest.fixture
def int8_engine(request: pytest.FixtureRequest) -> None:
    before = torch.backends.quantized.engine
    supported = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "x86" if "x86" in supported else "qnnpack"
    if before != "none":  # the default on some machines, but can't be set back
        request.addfinalizer(
            lambda: setattr(torch.backends.quantized, "engine", before)
        )


def test_inference_cost_of_a_linear_layer() -> None:
    model = nn.Linear(8, 4)  # 8 * 4 weights + 4 biases
    cost = inference_cost(model, torch.rand(1, 8), batch_sizes=(1, 2))
    assert cost["params_m"] == pytest.approx(36 / 1e6)
    assert cost["size_mb"] == pytest.approx(36 * 4 / 1e6)
    assert cost["gflops"] == pytest.approx(2 * 8 * 4 / 1e9)  # 2 FLOPs per multiply-add
    assert 0 < cost["latency_ms_median"] <= cost["latency_ms_p95"]
    assert cost["throughput_img_s"] > 0
    assert cost["throughput_batch"] in (1, 2)
    assert cost["throughput_spread"] >= 0


# For N tokens of width d, L layers, patch size p and C classes, the FLOPs are
# L * (24 * N * d^2 + 4 * N^2 * d) + 2 * (N - 1) * 3 * p^2 * d + 2 * d * C
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("heads", "width", "flops"),
    [
        (3, 192, 733_754_496),  # vit_ti
        (4, 256, 1_285_047_808),  # an even number of heads allows the fast path
    ],
)
def test_flops_of_a_vit_include_attention(
    heads: int, width: int, flops: int, device: str
) -> None:
    model = VisionTransformer(64, 8, 12, heads, width, 4 * width, num_classes=11)
    two_images = torch.rand(2, 3, 64, 64, device=device)
    cost = inference_cost(model, two_images, batch_sizes=())
    assert cost["gflops"] == pytest.approx(flops / 1e9, rel=1e-12)  # for one image
    assert torch.backends.mha.get_fastpath_enabled()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.usefixtures("int8_engine")
def test_a_dynamic_int8_model_counts_its_packed_weights() -> None:
    dense = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.LayerNorm(4))
    int8 = torch.ao.quantization.quantize_dynamic(dense, {nn.Linear}, torch.qint8)
    cost = inference_cost(int8, torch.rand(1, 8), batch_sizes=())
    assert cost["params_m"] == pytest.approx((8 * 4 + 4 + 8) / 1e6)
    # int8 weights; fp32 biases, norm and scale; int64 zero point
    assert cost["size_mb"] == pytest.approx((8 * 4 + 4 * (4 + 8 + 1) + 8) / 1e6)
    assert cost["gflops"] == pytest.approx(2 * 8 * 4 / 1e9)
    assert weight_dtypes(int8) == ["float32", "qint8"]


def test_weight_dtypes_leave_out_buffers() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.BatchNorm1d(4)).half()
    assert weight_dtypes(model) == ["float16"]  # not the int64 batch counter


class Int8Conv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.ao.nn.quantized.Conv2d(4, 8, 3, groups=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(torch.quantize_per_tensor(x, 0.1, 0, torch.quint8))


@pytest.mark.usefixtures("int8_engine")
def test_costs_of_a_static_int8_convolution() -> None:
    cost = inference_cost(Int8Conv(), torch.rand(1, 4, 8, 8), batch_sizes=())
    # [8, 6, 6] outputs, each from a 3 x 3 kernel over 4 / 2 channels
    assert cost["gflops"] == pytest.approx(2 * (8 * 6 * 6) * (2 * 3 * 3) / 1e9)
    assert cost["params_m"] == pytest.approx((8 * 2 * 3 * 3 + 8) / 1e6)


def test_weight_bits_set_the_size_of_the_named_weights() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.BatchNorm1d(4))
    cost = inference_cost(
        model, torch.rand(1, 8), batch_sizes=(), weight_bits={"0.weight": 4}
    )
    # 4-bit weights; fp32 biases, norm weights and running statistics; int64 counter
    assert cost["size_mb"] == pytest.approx((8 * 4 / 2 + 4 * (4 + 8 + 8) + 8) / 1e6)
    assert cost["params_m"] == pytest.approx((8 * 4 + 4 + 8) / 1e6)


def test_an_unknown_name_in_weight_bits_is_refused() -> None:
    with pytest.raises(ValueError, match="wieght"):
        inference_cost(nn.Linear(8, 4), torch.rand(1, 8), weight_bits={"wieght": 4})


@pytest.mark.parametrize("name", ["0.weight", "1.weight"])
def test_tied_weights_count_once(name: str) -> None:
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    model[1].weight = model[0].weight
    cost = inference_cost(
        model, torch.rand(1, 4), batch_sizes=(), weight_bits={name: 8}
    )
    assert cost["params_m"] == pytest.approx(16 / 1e6)
    assert cost["size_mb"] == pytest.approx(16 / 1e6)


def test_a_pruned_model_is_measured_straight_after_training() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.ReLU())
    prune.l1_unstructured(model[0], "weight", amount=0.5)
    model(torch.rand(2, 8)).sum().backward()  # leaves a non-leaf weight on the layer
    cost = inference_cost(
        model, torch.rand(1, 8), batch_sizes=(), weight_bits={"0.weight_mask": 1}
    )
    assert cost["params_m"] == pytest.approx(36 / 1e6)
    assert cost["size_mb"] == pytest.approx((36 * 4 + 32 / 8) / 1e6)
    assert cost["gflops"] == pytest.approx(2 * 8 * 4 / 1e9)
    assert model[0].weight.grad_fn is not None


class CachesFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 4)
        self.features: list[dict[str, Tensor]] = []

    def forward(self, x: Tensor) -> Tensor:
        self.features = [{"embed": self.linear(x)}]
        return self.features[0]["embed"]


def test_features_cached_in_training_are_left_alone() -> None:
    model = CachesFeatures()
    trained_on = model(torch.rand(2, 8))
    cost = inference_cost(model, torch.rand(1, 8), batch_sizes=())
    assert cost["params_m"] == pytest.approx(36 / 1e6)
    assert model.features[0]["embed"] is trained_on


class Halve(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        return weight / 2


def test_a_parametrized_model_is_measured() -> None:
    model = nn.Sequential(nn.Linear(8, 4))
    parametrize.register_parametrization(model[0], "weight", Halve())
    model(torch.rand(2, 8)).sum().backward()
    original = "0.parametrizations.weight.original"
    cost = inference_cost(
        model, torch.rand(1, 8), batch_sizes=(1,), weight_bits={original: 8}
    )
    assert cost["params_m"] == pytest.approx(36 / 1e6)
    assert cost["size_mb"] == pytest.approx((32 + 4 * 4) / 1e6)
    assert cost["gflops"] == pytest.approx(2 * 8 * 4 / 1e9)


class FitsUpTo(nn.Module):
    """Runs out of memory above `limit` images."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def forward(self, x: Tensor) -> Tensor:
        if len(x) > 2 * self.limit:
            raise AssertionError("tried a larger batch after running out of memory")
        if len(x) > self.limit:
            raise torch.OutOfMemoryError("out of memory")
        return x


def test_throughput_stops_at_the_first_batch_size_that_does_not_fit() -> None:
    cost = inference_cost(FitsUpTo(2), torch.rand(1, 8), batch_sizes=(1, 2, 4, 8))
    assert cost["throughput_batch"] in (1, 2)
    assert cost["throughput_img_s"] > 0


def test_throughput_is_absent_if_no_batch_size_fits() -> None:
    cost = inference_cost(FitsUpTo(2), torch.rand(1, 8), batch_sizes=(4,))
    assert not any(name.startswith("throughput") for name in cost)
    assert "latency_ms_median" in cost


def test_peak_memory_is_absent_off_cuda() -> None:
    cost = inference_cost(nn.Linear(8, 4), torch.rand(1, 8), batch_sizes=())
    assert not any(name.startswith("peak_mem") for name in cost)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_peak_memory_is_what_the_model_adds() -> None:
    teacher = nn.Linear(4096, 4096, device="cuda")  # 67 MB, not to be counted
    student = nn.Linear(1024, 1024)
    image = torch.rand(1, 1024, device="cuda")
    cost = inference_cost(student, image, batch_sizes=(1, 2))
    weights = 4 * (1024 * 1024 + 1024) / 1e6
    for name, size in {"b1": 1, "b64": 64, "best": cost["throughput_batch"]}.items():
        needed = weights + 2 * size * 4 * 1024 / 1e6  # the batch and its output
        assert needed <= cost[f"peak_mem_mb_{name}"] < needed + 10
    assert teacher.weight.is_cuda and not student.weight.is_cuda


def test_the_callers_model_is_unchanged() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.BatchNorm1d(4), nn.Dropout(0.5))
    model[1].eval()  # e.g. a frozen norm in a model that is training
    before = copy.deepcopy(model.state_dict())
    inference_cost(model, torch.rand(1, 8), batch_sizes=())
    assert [module.training for module in model.modules()] == [True, True, False, True]
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert all(p.requires_grad and not p.is_inference() for p in model.parameters())
