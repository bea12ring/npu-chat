"""
npu_demo.py - run neural-network inference on the Intel AI Boost NPU (Core Ultra) via OpenVINO.

Usage:
    python npu_demo.py                     # built-in benchmark model, NPU vs CPU
    python npu_demo.py --devices NPU       # NPU only
    python npu_demo.py --model model.onnx  # run your own ONNX / OpenVINO IR model on the NPU
    python npu_demo.py --seconds 30        # longer run (watch "NPU" in Task Manager > Performance)
"""
import argparse
import sys
import time

import numpy as np
import openvino as ov

try:
    import openvino.opset13 as ops
except ImportError:  # older OpenVINO releases
    from openvino.runtime import opset13 as ops


def build_mlp(batch: int, width: int, layers: int, seed: int = 0) -> ov.Model:
    """A stack of dense layers - pure matrix multiplication, which is what NPUs are built for."""
    rng = np.random.default_rng(seed)
    x = ops.parameter([batch, width], np.float32, name="input")
    h = x
    for i in range(layers):
        w = (rng.standard_normal((width, width)) / np.sqrt(width)).astype(np.float32)
        h = ops.matmul(h, ops.constant(w), False, False)
        if i < layers - 1:
            h = ops.relu(h)
    return ov.Model([h], [x], "npu_demo_mlp")


def load_model(core: ov.Core, path: str) -> ov.Model:
    """Read an ONNX/IR model; the NPU needs static shapes, so any dynamic dim becomes 1."""
    model = core.read_model(path)
    if model.is_dynamic():
        new_shapes = {}
        for inp in model.inputs:
            dims = [d.get_length() if d.is_static else 1 for d in inp.get_partial_shape()]
            new_shapes[inp] = ov.PartialShape(dims)
        model.reshape(new_shapes)
        print(f"  dynamic shapes fixed to: {[list(s.to_shape()) for s in new_shapes.values()]}")
    return model


def make_inputs(compiled: ov.CompiledModel, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    feeds = {}
    for inp in compiled.inputs:
        dtype = inp.element_type.to_dtype()
        shape = list(inp.shape)
        if np.issubdtype(dtype, np.integer):
            feeds[inp] = rng.integers(0, 100, size=shape).astype(dtype)
        else:
            feeds[inp] = rng.standard_normal(shape).astype(dtype)
    return feeds


def run_latency(compiled, feeds, seconds):
    req = compiled.create_infer_request()
    out = req.infer(feeds)[0].copy()  # warm-up + keep output for accuracy check
    lat = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        t = time.perf_counter()
        req.infer(feeds)
        lat.append(time.perf_counter() - t)
    return out, np.array(lat)


def run_throughput(compiled, feeds, seconds):
    queue = ov.AsyncInferQueue(compiled)  # number of parallel requests chosen by the device
    done = 0

    def on_done(_req, _userdata):
        nonlocal done
        done += 1

    queue.set_callback(on_done)
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        queue.start_async(feeds)
    queue.wait_all()
    return done / (time.perf_counter() - start), len(queue)


def main():
    ap = argparse.ArgumentParser(description="Run inference on the Intel NPU with OpenVINO")
    ap.add_argument("--model", help="ONNX (.onnx) or OpenVINO IR (.xml) model; default: built-in MLP")
    ap.add_argument("--devices", default="NPU,CPU", help="comma-separated, e.g. NPU,CPU,GPU")
    ap.add_argument("--seconds", type=float, default=5.0, help="duration of each benchmark phase")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=12)
    args = ap.parse_args()

    core = ov.Core()
    print(f"OpenVINO {ov.get_version()}")
    print("Available devices:")
    for dev in core.available_devices:
        print(f"  {dev:6s} {core.get_property(dev, 'FULL_DEVICE_NAME')}")

    devices = [d.strip().upper() for d in args.devices.split(",") if d.strip()]
    missing = [d for d in devices if d not in core.available_devices]
    if "NPU" in missing:
        sys.exit("\nNPU not visible to OpenVINO. Update the Intel NPU driver "
                 "(Device Manager > Neural processors > Intel(R) AI Boost) and retry.")
    devices = [d for d in devices if d not in missing]

    if args.model:
        print(f"\nModel: {args.model}")
        model = load_model(core, args.model)
        flops = None
    else:
        model = build_mlp(args.batch, args.width, args.layers)
        flops = 2 * args.batch * args.width * args.width * args.layers
        print(f"\nModel: built-in MLP  batch={args.batch} width={args.width} layers={args.layers} "
              f"({flops / 1e9:.2f} GFLOP per inference)")

    results, reference = {}, None
    for dev in devices:
        print(f"\n=== {dev} ===")
        t = time.perf_counter()
        compiled = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
        print(f"  compile time      : {time.perf_counter() - t:.2f} s")
        feeds = make_inputs(compiled)

        out, lat = run_latency(compiled, feeds, args.seconds)
        print(f"  latency  (median) : {np.median(lat) * 1e3:.2f} ms   p90 {np.percentile(lat, 90) * 1e3:.2f} ms")
        if flops:
            print(f"  compute (1 req)   : {flops / np.median(lat) / 1e9:.1f} GFLOP/s")

        compiled_tp = core.compile_model(model, dev, {"PERFORMANCE_HINT": "THROUGHPUT"})
        fps, nreq = run_throughput(compiled_tp, make_inputs(compiled_tp), args.seconds)
        print(f"  throughput        : {fps:.1f} inferences/s  ({nreq} parallel requests)")
        if flops:
            print(f"  compute (max)     : {flops * fps / 1e9:.1f} GFLOP/s")

        if reference is None:
            reference = (dev, out)
        else:
            diff = np.abs(out.astype(np.float32) - reference[1].astype(np.float32))
            scale = np.abs(reference[1]).max() + 1e-9
            print(f"  max diff vs {reference[0]:4s} : {diff.max():.4g} (relative {diff.max() / scale:.2%})")
        results[dev] = (np.median(lat), fps)

    if len(results) > 1:
        print("\n=== Summary ===")
        base = next(iter(results))
        for dev, (lat, fps) in results.items():
            print(f"  {dev:4s}  {lat * 1e3:8.2f} ms   {fps:8.1f} inf/s   "
                  f"({results[base][0] / lat:.2f}x latency, {fps / results[base][1]:.2f}x throughput vs {base})")


if __name__ == "__main__":
    main()
