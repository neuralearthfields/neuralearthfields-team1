"""Store the hash table of an exported model in half precision. No GPU needed.

The table is saved as float16 and cast back to float32 when the model runs, so
the arithmetic is unchanged; only the stored values are rounded. The file gets
about half as large. Rounding can flip predictions, so the mistakes on the
training points are counted again before the submission is packed.

    uv run --with onnxruntime python half_precision.py
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import onnx
import pyarrow.compute as pc
import pyarrow.parquet as pq
from onnx import TensorProto, helper, numpy_helper

CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", type=Path, default=Path("outputs/model_float32.onnx")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--train", type=Path, default=Path("data/worldcover_train.parquet")
    )
    parser.add_argument(
        "--min-size", type=int, default=100_000, help="smaller tensors stay float32"
    )
    return parser.parse_args()


def to_half(model, min_size):
    """Replace every large float32 weight by a float16 copy and a Cast to float32."""
    casts = []
    for index, weight in enumerate(model.graph.initializer):
        if weight.data_type != TensorProto.FLOAT or np.prod(weight.dims) < min_size:
            continue
        values = numpy_helper.to_array(weight)
        half = values.astype("float16")
        assert np.isfinite(half).all(), f"{weight.name} does not fit in float16"
        name = weight.name
        model.graph.initializer[index].CopyFrom(
            numpy_helper.from_array(half, f"{name}_half")
        )
        casts.append(
            helper.make_node("Cast", [f"{name}_half"], [name], to=TensorProto.FLOAT)
        )
        print(
            f"{name}: {values.size:,} values, largest change {np.abs(half - values).max():.2e}"
        )
    for cast in reversed(casts):
        model.graph.node.insert(0, cast)
    onnx.checker.check_model(model)
    return model


def mistakes(path, coords, targets, chunk_size=2**18):
    import onnxruntime  # not a project dependency; train_half.py imports to_half only

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sum(
        int(
            (
                session.run(["logits"], {"coords": coords[i : i + chunk_size]})[
                    0
                ].argmax(1)
                != targets[i : i + chunk_size]
            ).sum()
        )
        for i in range(0, len(targets), chunk_size)
    )


def main():
    args = parse_args()
    table = pq.read_table(args.train, columns=["worldcover", "geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    coords = np.column_stack((lon, lat)).astype("float32")
    targets = np.searchsorted(CLASS_CODES, table["worldcover"].to_numpy())

    result = args.output / "model.onnx"
    onnx.save(to_half(onnx.load(args.model), args.min_size), result)
    for name, path in (("float32", args.model), ("float16", result)):
        size, errors = path.stat().st_size / 1e6, mistakes(path, coords, targets)
        print(f"{name}: P = {size:.3f} MB, E = {errors:,}, S = {size + errors**2:,.1f}")
    with zipfile.ZipFile(
        args.output / "submission.zip", "w", zipfile.ZIP_STORED
    ) as archive:
        archive.write(result, arcname="model.onnx")
    print(f"Wrote {args.output / 'submission.zip'}")


if __name__ == "__main__":
    main()
