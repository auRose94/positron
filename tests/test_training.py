"""End to end: data, quantization-aware training, storage, and the command line."""

import json

import pytest
import torch

import positron as pt
from positron.cli import main


def moons(seed=0):
    x, y = pt.data.two_moons(2400, noise=0.2, seed=seed)
    return pt.data.train_test_split(x, y, 0.25, seed)


def build(weight, activation, hidden=(32,), normalize=True):
    torch.manual_seed(0)
    if weight == "float32":
        return pt.MLP(2, hidden, 2, config=pt.FLOAT, normalize=normalize)
    config = pt.PositConfig(weight=pt.parse_format(weight), activation=pt.parse_format(activation))
    return pt.MLP(2, hidden, 2, config=config, normalize=normalize)


def test_synthetic_datasets():
    x, y = pt.data.two_moons(1000, seed=0)
    assert x.shape == (1000, 2) and y.shape == (1000,) and set(y.tolist()) == {0, 1}
    assert torch.equal(x, pt.data.two_moons(1000, seed=0)[0])  # deterministic for a seed
    assert not torch.equal(x, pt.data.two_moons(1000, seed=1)[0])
    assert pt.data.two_moons(1001)[0].shape == (1001, 2)  # odd counts work
    x, y = pt.data.spirals(900, classes=3, seed=0)
    assert x.shape == (900, 2) and y.tolist().count(0) == 300 and int(y.max()) == 2
    x_train, y_train, x_test, y_test = pt.data.train_test_split(x, y, 0.25, 0)
    assert len(x_train) == 675 and len(x_test) == 225 and set(y_test.tolist()) <= {0, 1, 2}


@pytest.fixture(scope="module")
def baseline_accuracy():
    """Test accuracy of the float32 model on two moons, trained exactly like the posit models."""
    x_train, y_train, x_test, y_test = moons()
    model = build("float32", None)
    model.fit_normalizer(x_train)
    pt.fit(model, x_train, y_train, epochs=30, seed=0)
    return pt.accuracy(model, x_test, y_test)


@pytest.mark.parametrize(
    "weight, activation, allowed_drop",
    [("float32", None, 0.0), ("posit16", "posit16", 0.03), ("posit8", "posit8", 0.06)],
)
def test_quantization_aware_training_on_two_moons(baseline_accuracy, weight, activation, allowed_drop):
    assert baseline_accuracy >= 0.93  # the task is learnable in the first place
    x_train, y_train, x_test, y_test = moons()
    model = build(weight, activation)
    model.fit_normalizer(x_train)
    history = pt.fit(model, x_train, y_train, epochs=30, seed=0)
    assert len(history) == 30 and history[-1]["loss"] < history[0]["loss"]
    assert history[-1]["epoch"] == 30 and 0.0 <= history[-1]["accuracy"] <= 1.0
    assert pt.accuracy(model, x_test, y_test) >= baseline_accuracy - allowed_drop
    assert pt.predict(model, x_test, batch_size=100).shape == (len(x_test), 2)


def test_fit_reports_validation_statistics():
    x_train, y_train, x_test, y_test = moons()
    history = pt.fit(build("posit8", "posit8"), x_train, y_train, epochs=2, seed=0, val=(x_test, y_test))
    assert all({"val_loss", "val_accuracy"} <= set(entry) for entry in history)


def test_a_trained_model_survives_storage(tmp_path):
    x_train, y_train, x_test, y_test = moons()
    model = build("posit8", "posit8")
    model.fit_normalizer(x_train)
    pt.fit(model, x_train, y_train, epochs=20, seed=0)
    path = tmp_path / "moons.pnn"
    pt.save(model, path, meta={"dataset": "two moons"})

    rebuilt = pt.load(pt.build_model(pt.read(path)[0]["arch"]), path)
    assert torch.equal(rebuilt(x_test), model(x_test))
    assert pt.accuracy(rebuilt, x_test, y_test) == pt.accuracy(model, x_test, y_test)

    report = pt.describe_file(path)
    posit = [t for t in report.tensors if t.kind == "posit"]
    assert posit and all(t.format == "posit8" and t.bits_per_value == 8 for t in posit)
    assert all(t.stored_bytes < t.fp32_bytes for t in posit)  # scales included, every tensor is smaller than float32
    assert report.meta == {"dataset": "two moons"}
    assert report.stored_bytes * 2 < report.fp32_bytes  # tensor data is less than half of float32
    assert report.file_bytes == path.stat().st_size and report.header_bytes > 0


def test_predict_and_calibrate():
    model = build("posit8", "posit8")
    x = torch.randn(13, 2)
    assert pt.predict(model, x, batch_size=7).shape == (13, 2)
    before = int(model.layers[0].act_scale_exp)
    pt.calibrate(model, 100.0 * x)
    assert int(model.layers[0].act_scale_exp) > before
    assert all(not layer._calibrating for _, layer in pt.iter_posit_layers(model))


def test_specs_and_configuration_round_trip():
    model = build("posit16_es1", "posit8")
    spec = model.posit_spec()
    assert pt.build_model(spec).posit_spec() == spec
    assert pt.build_model(build("float32", None).posit_spec()).config is None
    config = model.config
    assert pt.PositConfig.from_spec(config.to_spec()) == config
    assert pt.PositConfig(accumulator="float32").accumulator == torch.float32
    with pytest.raises(ValueError):
        pt.build_model({"type": "transformer"})
    with pytest.raises(ValueError):
        pt.MLP(2, activation="swish")
    with pytest.raises(ValueError):
        pt.PositConfig(weight=None)
    with pytest.raises(ValueError):
        pt.PositConfig(overflow="explode")
    with pytest.raises(ValueError):
        pt.PositConfig(accumulator="int8")
    with pytest.raises(TypeError):
        pt.MLP(2, config=8)


def test_cli_demo_train_and_inspect(tmp_path, capsys):
    out = tmp_path / "demo.pnn"
    assert main(["demo", "--epochs", "2", "--hidden", "8", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "float32" in text and "posit16" in text and "posit8" in text and "regime mix" in text
    assert out.exists()

    assert main(["inspect", str(out)]) == 0
    assert "posit8" in capsys.readouterr().out

    assert main(["inspect", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tensors"] and report["meta"]["dataset"] == "two moons"

    trained = tmp_path / "spirals.pnn"
    assert main(["train", "--epochs", "1", "--data", "spirals", "--weight-format", "posit16_es1", "--out", str(trained)]) == 0
    text = capsys.readouterr().out
    assert "test accuracy" in text and "posit16_es1" in text and trained.exists()
