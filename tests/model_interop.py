"""Check double-precision XOR exchange with PyTorch and ONNX Runtime on CPU."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file, save_file
except ImportError as exc:
    raise SystemExit(
        f"Model interop requires numpy, torch, safetensors, onnx and onnxruntime. {exc}"
    ) from exc


X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float64)


def predictions(executable, *args):
    output = subprocess.check_output([executable, *args], text=True)
    rows = re.findall(r"^([01]) XOR ([01])\s+(\S+)\s+target [01]$", output, re.MULTILINE)
    if [(int(a), int(b)) for a, b, _ in rows] != [tuple(row) for row in X.tolist()]:
        raise AssertionError(f"Expected four XOR predictions in sample order:\n{output}")
    return np.array([[float(value)] for _, _, value in rows])


def check_cli(actual, expected):
    # xor_training prints eight digits after the decimal point.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-9, equal_nan=False)


def check_onnx(path, model):
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    nodes = graph.graph.node
    if [n.op_type for n in nodes] != ["Gemm", "Relu", "Gemm"]:
        raise AssertionError(f"Unexpected node sequence in {path}")
    for node in (nodes[0], nodes[2]):
        if not any(attr.name == "transB" and attr.i == 1 for attr in node.attribute):
            raise AssertionError(f"Expected Gemm with transB=1 in {path}")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (input_info,) = session.get_inputs()
    (output_info,) = session.get_outputs()
    for info, width in ((input_info, 2), (output_info, 1)):
        if info.shape[1:] != [width] or isinstance(info.shape[0], int):
            raise AssertionError(f"Expected dynamic [N, {width}] for {info.name} in {path}")
    for batch in (X, X[:1]):
        (actual,) = session.run(None, {input_info.name: batch.numpy()})
        expected = model(batch).detach().numpy()
        if actual.dtype != np.float64 or actual.shape != expected.shape:
            raise AssertionError(f"Expected a double [N, 1] output from {path}")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False)


def run(executable, directory):
    weights = directory / "cpp.safetensors"
    graph = directory / "cpp.onnx"
    train = ("5489", "2", "--shuffle", "42", "--save")
    saved_weights = predictions(executable, *train, weights)
    saved_graph = predictions(executable, *train, graph)

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1)
    ).double().eval()
    state = load_file(str(weights))
    if any(value.dtype != torch.float64 for value in state.values()):
        raise AssertionError("Expected double-precision Safetensors weights")
    model.load_state_dict(state, strict=True)
    expected = model(X).detach().numpy()
    check_cli(saved_weights, expected)
    check_cli(saved_graph, expected)
    check_onnx(graph, model)

    # Distinct predictions ensure the C++ loader actually uses the Python weights.
    with torch.no_grad():
        model[2].bias.add_(0.375)
    modified = model(X).detach().numpy()
    np.testing.assert_allclose(modified, expected + 0.375, rtol=0, atol=1e-12)
    weights = directory / "torch.safetensors"
    save_file(model.state_dict(), str(weights))
    check_cli(predictions(executable, "--load", weights), modified)

    graph = directory / "torch.onnx"
    torch.onnx.export(
        model, X, str(graph), dynamo=False, opset_version=17,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    check_onnx(graph, model)
    check_cli(predictions(executable, "--load", graph), modified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xor_training", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        run(args.xor_training.resolve(), Path(folder))
    print("Safetensors and ONNX predictions match in both directions.")
