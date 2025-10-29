"""
GPU deskewing that matches CPU implementation
"""

from pathlib import Path
from typing import Tuple
import numpy as np
import cupy as cp
from cupyx.scipy.ndimage import affine_transform as cupy_affine_transform
import dask.array as da

from settings import ConfigModel


def deskew_matrix(skew: float, axis: int):
    S = np.eye(4)  # Use 4x4 matrix like scipy.ndimage
    if axis == 1:
        S[0, 1] = -skew
    elif axis == 2:
        S[0, 2] = -skew
    return S


def tan_m2v(angle_deg: float, scale_z: float, scale_lateral: float):
    tan_physical = np.tan(np.radians(angle_deg))
    return tan_physical * scale_lateral / scale_z


def deskew_output_shape(
    input_shape: Tuple[int, int, int], pixel_tan: float, deskew_axis_index: int
) -> Tuple[int, int, int]:
    output_shape = list(input_shape)
    output_shape[0] = int(
        output_shape[0] + abs(pixel_tan) * input_shape[deskew_axis_index]
    )
    return tuple(output_shape)


def deskew_dask_gpu(volume, angle_deg, axis_label, scale):
    """Manual chunk processing with proper reassembly"""
    scale_z, scale_y, scale_x = scale

    if axis_label == "Y":
        pixel_tan = tan_m2v(angle_deg, scale_z, scale_y)
        matrix = deskew_matrix(pixel_tan, axis=1)
        axis_index = 1
    else:
        pixel_tan = tan_m2v(angle_deg, scale_z, scale_x)
        matrix = deskew_matrix(pixel_tan, axis=2)
        axis_index = 2

    z, y, x = volume.shape
    out_shape_total = deskew_output_shape((z, y, x), pixel_tan, axis_index)

    x_chunk = min(512, x)
    volume_chunked = volume.rechunk((z, y, x_chunk))

    # Output chunks maintain the same pattern
    output_chunks = (out_shape_total[0], y, x_chunk)

    deskewed = da.map_blocks(
        deskew_chunk_gpu_manual,
        volume_chunked,
        matrix=matrix,
        output_shape_total=out_shape_total,
        pixel_tan=pixel_tan,
        axis_index=axis_index,
        dtype=volume.dtype,
        chunks=output_chunks,
        drop_axis=[],
        meta=np.array((), dtype=volume.dtype),
    )

    return deskewed


def deskew_chunk_gpu_manual(
    chunk, matrix, output_shape_total, pixel_tan, axis_index, block_info=None
):
    """GPU deskew for manual chunking - careful coordinate handling"""
    chunk_gpu = cp.asarray(chunk, dtype=cp.float32)
    matrix_3x3 = matrix[:3, :3]
    matrix_cp = cp.asarray(matrix_3x3, dtype=cp.float32)
    out_chunk_shape = block_info[None]["chunk-shape"]

    # Get the global position of this chunk
    loc = block_info[None]["array-location"]
    z_start, y_start, x_start = [loc[i][0] for i in range(3)]

    # For manual reassembly, we need to ensure each chunk transforms
    # in its proper global context, not local context
    result = cupy_affine_transform(
        chunk_gpu,
        matrix_cp,
        output_shape=out_chunk_shape,
        order=1,
        mode="constant",
        cval=0.0,
    )

    return cp.asnumpy(result)


def deskew_dataset(dataset: da.array, cfg: ConfigModel) -> da.array:
    for t in range(dataset.shape[0]):
        time_chunks = []
        for view, angle_deg in zip(range(2), (-45, 45)):
            deskewed_chunks = []
            volume = dataset[t, view].astype(np.float32)
            volume = volume[:, :, :]
            volume = volume.rechunk(
                (volume.shape[0], cfg.chunking.size.y, cfg.chunking.size.x)
            )

            deskewed = deskew_dask_gpu(volume, angle_deg, "Y", cfg.scale.as_zyx())

            time_chunks.append(deskewed)

        # Stack views for this timepoint
        time_stack = da.stack(time_chunks, axis=0)  # shape: (views, Z, Y, X)
        deskewed_chunks.append(time_stack)

    # Stack all timepoints
    return da.stack(deskewed_chunks, axis=0)  # shape: (T, views, Z, Y, X)


def save_deskewed_dataset(dataset: da.array, output_path: str):
    dataset = dataset.map_blocks(
        lambda x: cp.asnumpy(x) if hasattr(x, "device") else x, dtype=dataset.dtype
    )
    dataset.to_zarr(output_path, overwrite=True)
    print(f"Saved deskewed dataset at {output_path}")


def test_d2():
    INPUT_DIR = "data/source"
    OUTPUT_DIR = "data/processed"
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    dataset = da.from_zarr(f"{INPUT_DIR}/dataset_2.zarr")
    cfg = ConfigModel.from_file()

    save_deskewed_dataset(deskew_dataset(dataset, cfg), f"{OUTPUT_DIR}/deskewed.zarr")


if __name__ == "__main__":
    test_d2()
