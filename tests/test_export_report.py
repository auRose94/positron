"""Storing weights as posits and reporting what was stored."""

import json
import math

import pytest
import torch

import positron as pt
from positron.format import posit8, posit16
from positron.nn import export as ex

@pytest.fixture(autouse=True)
def _no_training():
    with torch.no_grad():  # nothing in this module trains
        yield


@pytest.mark.parametrize("nbits", range(1, 33))
def test_pack_unpack_round_trip(nbits):
    generator = torch.Generator().manual_seed(nbits)
    for count in (0, 1, 7, 1000):
        codes = torch.randint(0, 1 << nbits, (count,), generator=generator)
        packed = ex.pack_bits(codes, nbits)
        assert len(packed) == (count * nbits + 7) // 8
        assert torch.equal(ex.unpack_bits(packed, count, nbits), codes)


def test_pack_bits_layout():
    # five bits per code, most significant bit first, zero padded: 10110 00111 -> 10110001 11000000
    assert ex.pack_bits(torch.tensor([0b10110, 0b00111]), 5) == bytes([0b10110001, 0b11000000])


def reference_pack(codes, nbits):
    """Bit by bit in plain Python: the layout the vectorized packer has to reproduce."""
    stream = "".join(format(int(code), f"0{nbits}b") for code in codes)
    stream += "0" * (-len(stream) % 8)
    return bytes(int(stream[at : at + 8], 2) for at in range(0, len(stream), 8))


def test_pack_unpack_across_chunk_boundaries(monkeypatch):
    monkeypatch.setattr(ex, "_CHUNK_TARGET", 64)  # real chunks hold about a million codes; the boundaries are what matter
    generator = torch.Generator().manual_seed(1)
    for nbits in (1, 3, 5, 8, 12, 16, 32):
        for count in (0, 1, 63, 64, 65, 200, 1000):
            codes = torch.randint(0, 1 << nbits, (count,), generator=generator)
            packed = ex.pack_bits(codes, nbits)
            assert packed == reference_pack(codes, nbits) and len(packed) == (count * nbits + 7) // 8
            assert torch.equal(ex.unpack_bits(packed, count, nbits), codes)


def test_weight_file_reads_tensors_on_demand(tmp_path):
    torch.manual_seed(0)
    model = pt.MLP(20, (64, 32), 3, config=pt.PositConfig(weight=posit8, activation=posit8), normalize=True)
    model.fit_normalizer(torch.randn(16, 20))
    path = tmp_path / "model.pnn"
    pt.save(model, path)
    assert not list(tmp_path.glob("*.partial"))  # the file appears under its own name only once complete

    header, payload = pt.read(path)
    weight_file = pt.WeightFile(path)
    assert weight_file.header == header and weight_file.header_bytes == pt.header_bytes(path)
    for record in header["tensors"]:
        assert weight_file.blob(record) == ex.tensor_bytes(record, payload)
    assert weight_file.payload() == payload

    (tmp_path / "other.bin").write_bytes(b"nope")
    with pytest.raises(ValueError, match="not a positron"):
        pt.WeightFile(tmp_path / "other.bin")


def test_scale_exponents_broadcast():
    assert ex.expand_exponents(torch.tensor([-3, -1, 2]), (3, 4)).shape == (3, 1)
    assert ex.expand_exponents(torch.tensor([5]), (3, 4)).shape == ()
    assert ex.expand_exponents(torch.tensor([5]), (3,)).shape == ()  # one exponent for a 1-D tensor
    assert ex.expand_exponents(torch.tensor([5, 2, 4]), (3,)).shape == (3,)


def test_save_and_load_round_trip(tmp_path):
    torch.manual_seed(0)
    model = pt.MLP(20, (64, 32), 3, config=pt.PositConfig(weight=posit8, activation=posit8), normalize=True)
    x = torch.randn(16, 20)
    model.fit_normalizer(x)
    path = tmp_path / "model.pnn"

    size = pt.save(model, path, meta={"epoch": 3})
    header, _ = pt.read(path)
    assert header["meta"] == {"epoch": 3} and header["arch"]["type"] == "mlp"

    rebuilt = pt.load(pt.build_model(header["arch"]), path)
    assert torch.equal(rebuilt(x), model(x))
    assert torch.equal(rebuilt.layers[0].act_scale_exp, model.layers[0].act_scale_exp)

    weight = next(r for r in header["tensors"] if r[0] == "layers.0.weight")
    assert ex.is_posit(weight) and tuple(weight[2]) == (8, 2) and weight[3] == 64  # format, one scale per channel
    assert weight[-1] == 20 * 64 + 64  # one byte per weight plus one int8 scale per output channel
    parameters = sum(p.numel() for p in model.parameters())
    assert size * 3 < parameters * 4  # at least three times smaller than the float32 weights alone
    header_size, payload_size = pt.measure(model, {"epoch": 3})  # the metadata the file was saved with
    assert payload_size + header_size == size and header_size < 700  # a lean header
    assert pt.header_bytes(path) == header_size

    (tmp_path / "foreign.bin").write_bytes(b"NOPE" + bytes(32))
    with pytest.raises(ValueError, match="not a positron weight file"):
        pt.read(tmp_path / "foreign.bin")
    with pytest.raises(FileNotFoundError):
        pt.read(tmp_path / "missing.pnn")


def test_weights_load_into_a_plain_float_model(tmp_path):
    """A float model with the same shape takes over the quantized weights."""
    torch.manual_seed(0)
    posit = pt.MLP(10, (32,), 2, config=pt.PositConfig(weight=posit8, activation=None))  # weights only
    x = torch.randn(64, 10)
    path = tmp_path / "model.pnn"
    pt.save(posit, path)

    plain = pt.load(pt.MLP(10, (32,), 2, config=pt.FLOAT), path)
    assert all(not isinstance(module, pt.PositLinear) for module in plain.modules())
    for posit_layer, plain_layer in zip(posit.layers, plain.layers):
        assert torch.equal(plain_layer.weight, posit_layer.effective_weight().float())
        assert torch.equal(plain_layer.bias, posit_layer.effective_bias().float())
    # the same weights in float32 arithmetic: agreement up to float32 summation order
    assert torch.allclose(plain(x), posit(x), rtol=1e-4, atol=1e-6)
    assert torch.equal(plain(x).argmax(1), posit(x).argmax(1))

    with pytest.raises(RuntimeError, match="size mismatch"):
        pt.load(pt.MLP(10, (16,), 2, config=pt.FLOAT), path)  # a differently shaped tensor is always an error


def test_a_realistic_layer_is_a_quarter_of_float32(tmp_path):
    torch.manual_seed(0)
    layer = pt.PositLinear(784, 128, config=pt.PositConfig(weight=posit8, activation=posit8))
    size = pt.save(layer, tmp_path / "layer.pnn")
    parameters = layer.weight.numel() + layer.bias.numel()
    assert parameters * 4 / size > 3.9  # one byte per weight; scales and header are about 2%


def test_strict_load_reports_missing_tensors(tmp_path):
    torch.manual_seed(0)
    config = pt.PositConfig(weight=posit8)
    model = pt.MLP(4, (8,), 2, config=config)
    path = tmp_path / "m.pnn"
    pt.save(model, path)
    with_normalization = pt.MLP(4, (8,), 2, config=config, normalize=True)
    with pytest.raises(RuntimeError, match="does not contain: in_mean, in_scale"):
        pt.load(with_normalization, path)  # the file has no normalization buffers
    restored = pt.load(with_normalization, path, strict=False)  # tolerated: those keep their defaults
    assert torch.equal(restored.in_mean, torch.zeros(4)) and torch.equal(restored.in_scale, torch.ones(4))
    assert torch.equal(restored.layers[0].effective_weight(), model.layers[0].effective_weight())


def test_describe_model_and_file_agree(tmp_path):
    torch.manual_seed(0)
    model = pt.MLP(6, (16,), 2, config=pt.PositConfig(weight=posit16, activation=posit8), normalize=True)
    model.fit_normalizer(torch.randn(50, 6))
    path = tmp_path / "model.pnn"
    pt.save(model, path)
    live, stored = pt.describe_model(model), pt.describe_file(path)
    assert live.header_bytes == stored.header_bytes and stored.file_bytes == path.stat().st_size
    from_model = {t.name: t for t in live.tensors}
    from_file = {t.name: t for t in stored.tensors}
    assert from_model.keys() == from_file.keys()
    for name, live in from_model.items():
        stored = from_file[name]
        assert live.kind == stored.kind and live.format == stored.format and live.count == stored.count
        assert live.stored_bytes == stored.stored_bytes  # scales included, exactly as in the file
        assert (live.min, live.max, live.mean, live.zero_fraction) == (stored.min, stored.max, stored.mean, stored.zero_fraction)
        assert live.code_entropy_bits == stored.code_entropy_bits and live.regime_counts == stored.regime_counts


def test_report_numbers():
    torch.manual_seed(0)
    layer = pt.PositLinear(50, 4, config=pt.PositConfig(weight=posit16))
    layer.weight.fill_(0.5)
    layer.bias.fill_(0.5)
    report = pt.describe_model(layer)
    by_name = {t.name: t for t in report.tensors}
    weight = by_name["weight"]
    assert weight.kind == "posit" and weight.format == "posit16" and weight.shape == [4, 50]
    assert weight.bits_per_value == 16 and weight.count == 200
    assert weight.stored_bytes == 404 and weight.fp32_bytes == 800  # 400 bytes of codes plus four int8 scales
    assert weight.code_entropy_bits == 0.0 and weight.zero_fraction == 0.0  # every code is the same one
    assert (weight.min, weight.max, weight.mean, weight.std) == (0.5, 0.5, 0.5, 0.0)
    assert weight.max_abs_error == 0.0 and weight.rmse_error == 0.0 and weight.snr_db == math.inf  # lossless
    assert weight.regime_counts == [(-1, 200)]  # 0.5 lies in regime -1
    assert by_name["act_scale_exp"].kind == "raw" and by_name["act_scale_exp"].dtype == "int64"
    assert report.count == 205 and report.fp32_bytes == 820  # 200 weights, 4 biases, one scale exponent

    codes = pt.encode(torch.tensor([0.0, 0.5, 1.0, 2.0]), posit8)
    info = pt.describe_codes("t", codes, posit8, torch.tensor([0]))
    assert info.code_entropy_bits == 2.0 and info.zero_fraction == 0.25  # four equally likely codes
    assert info.regime_counts == [(-1, 1), (0, 2)]  # 0.5 is in regime -1; 1 and 2 are in regime 0; zero has none

    text = report.to_table()
    assert "posit16" in text and "weight" in text and "regime mix" in text
    json.dumps(report.to_dict(), allow_nan=False)  # strict JSON, even with the infinite SNR


def test_report_keeps_one_scale_exponent_per_group():
    """A report lists the scales a tensor stores, one per group: not one per weight.

    For a language model's weights the per-weight list is gigabytes of Python.
    """
    layer = pt.PositLinear(50, 4, config=pt.PositConfig(weight=posit16, group_size=10))
    info = {t.name: t for t in pt.describe_model(layer).tensors}["weight"]
    assert info.count == 200 and len(info.scale_exp) == 4 * 5
    report = pt.describe_codes("t", torch.arange(6).reshape(2, 3), posit8, torch.tensor([-3, -4]))
    assert report.scale_exp == [-3, -4]


def test_statistics_are_gathered_slice_by_slice(monkeypatch):
    """Statistics are accumulated in float64 over slices: a table of a billion values needs no copy of itself."""
    monkeypatch.setattr(pt.nn.report, "_STATS_CHUNK", 1000)
    torch.manual_seed(0)
    values = torch.randn(2500)
    info = pt.nn.report.describe_raw("t", values)
    double = values.double()
    assert info.count == 2500
    assert (info.min, info.max) == (double.min().item(), double.max().item())
    assert info.mean == pytest.approx(double.mean().item(), rel=1e-12)
    assert info.std == pytest.approx(double.std().item(), rel=1e-12)  # the sample standard deviation, as before
    assert info.zero_fraction == 0.0
    assert pt.nn.report.describe_raw("empty", torch.zeros(0)).count == 0


def test_no_posit_tensors_is_all_raw():
    model = pt.MLP(3, (4,), 2, config=pt.FLOAT)
    report = pt.describe_model(model)
    assert all(t.kind == "raw" and t.dtype == "float32" for t in report.tensors)
    assert report.stored_bytes == report.fp32_bytes and report.header_bytes > 0  # no compression, header only
