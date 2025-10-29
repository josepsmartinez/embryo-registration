from pathlib import Path
import shutil

import zarr
import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import affine_transform
from scipy.optimize import minimize
import SimpleITK as sitk

from settings import ConfigModel
from phase_correlation import compute_phase_correlation_3d


def min_max_normalize_3d(volume):
    min_val = np.min(volume)
    max_val = np.max(volume)
    normalized_volume = (volume - min_val) / (max_val - min_val)
    return normalized_volume


def center_of_mass(mass_array):
    total_mass = np.sum(mass_array)

    if total_mass == 0:
        return (np.nan, np.nan)

    rows, cols = np.indices(mass_array.shape)

    weighted_y_sum = np.sum(mass_array * rows)
    weighted_x_sum = np.sum(mass_array * cols)

    y_center_of_mass = weighted_y_sum / total_mass
    x_center_of_mass = weighted_x_sum / total_mass

    return (y_center_of_mass, x_center_of_mass)


def compute_rigid_registration(fixed, moving, initial_params=None):
    if initial_params is None:
        # Start with phase correlation for translation
        initial_params = compute_phase_correlation_3d(fixed, moving)
        initial_params = np.concatenate([initial_params, [0, 0, 0]])

    def objective(params):
        tz, ty, tx = params[:3]
        transformed = affine_transform(
            moving, matrix=cp.eye(3), offset=[-tz, -ty, -tx], order=1, mode="constant"
        )

        # Normalized cross-correlation (better than MSE)
        # Use overlap region only
        mask = (fixed > 0) & (transformed > 0)
        if cp.sum(mask) < 1000:
            return 1e10  # Invalid transform

        fixed_masked = fixed[mask]
        moving_masked = transformed[mask]

        # Normalized correlation
        fixed_norm = (fixed_masked - cp.mean(fixed_masked)) / (
            cp.std(fixed_masked) + 1e-8
        )
        moving_norm = (moving_masked - cp.mean(moving_masked)) / (
            cp.std(moving_masked) + 1e-8
        )

        ncc = -cp.mean(fixed_norm * moving_norm)  # Negative for minimization

        return float(ncc.get())

    result = minimize(
        objective,
        initial_params,
        # method="Powell",
        method="Nelder-Mead",
        options={"maxiter": 5000},
    )
    return result.x


# Compute registration on downsampled data
def compute_registration_params(view0_zarr, view1_zarr, downsample=4):
    v0_sample = view0_zarr[::downsample, ::downsample, ::downsample]
    v1_sample = view1_zarr[::downsample, ::downsample, ::downsample]

    v0_gpu = cp.array(v0_sample)
    v1_gpu = cp.array(v1_sample)

    params = compute_rigid_registration(v0_gpu, v1_gpu)
    params[:3] = params[:3] * downsample
    return params


def rigid_registration_mutual_information(
    reference_array, moving_array, spacing_ratio, initial_shifts, downsample=4
):
    reference_array = np.array(
        reference_array[::downsample, ::downsample, ::downsample]
    )
    moving_array = np.array(moving_array[::downsample, ::downsample, ::downsample])

    # 1. Convert NumPy arrays to SimpleITK Image objects
    # Note: SITK expects (X, Y, Z) order; convert from our (Z, Y, X)
    fixed_image = sitk.GetImageFromArray(reference_array.transpose(2, 1, 0))
    moving_image = sitk.GetImageFromArray(moving_array.transpose(2, 1, 0))

    # Optional: Set common origin, spacing, and direction (essential for accurate registration)
    # If your data is anisotropic and unscaled, you must set the spacing here!
    # e.g., spacing = (X_pixel_size, Y_pixel_size, Z_step_size)
    # The ratio of the Z-step size to the pixel size is the 5.527 you mentioned.
    spacing_ratio = 5.527
    fixed_image.SetSpacing([1.0, 1.0, spacing_ratio])
    moving_image.SetSpacing([1.0, 1.0, spacing_ratio])

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=200)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=0.1,  # Initial step size
        minStep=0.0001,  # Stop condition
        numberOfIterations=100,  # Max iterations
        # numberOfIterations=25
    )
    R.SetInterpolator(sitk.sitkLinear)

    print("Starting Mutual Information Registration...")
    initial_transform = sitk.Euler3DTransform()
    initial_transform.SetTranslation(
        [initial_shifts[2], initial_shifts[1], initial_shifts[0]]
    )
    R.SetInitialTransform(initial_transform)

    final_transform = R.Execute(fixed_image, moving_image)

    print("Computing registered visualization")
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_image)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(final_transform)
    out_image = resampler.Execute(moving_image)

    # TODO: implement chunk pattern for applying final_transform in GPU

    registered_array = sitk.GetArrayFromImage(out_image).transpose(2, 1, 0)
    fixed_array = sitk.GetArrayFromImage(fixed_image).transpose(2, 1, 0)

    return fixed_array, registered_array, final_transform


def register_views(deskewed_v0: zarr.array, deskewed_v1: zarr.array, cfg: ConfigModel):
    spacing_ratio = 1 / cfg.scale.y

    deskewed_v0 = min_max_normalize_3d(deskewed_v0)
    deskewed_v1 = min_max_normalize_3d(deskewed_v1)

    registration_params = compute_registration_params(
        deskewed_v0, deskewed_v1, downsample=cfg.image_registration.downsample_scale
    )

    # Returning registration params and images from alignment optimization (downsampled)
    fixed, registered, registration_params = rigid_registration_mutual_information(
        deskewed_v0, deskewed_v1, spacing_ratio, registration_params[:3]
    )

    print(f"Registration params: {registration_params}")

    return fixed, registered

def visualize_registration(fixed: zarr.array, registered: zarr.array):
    # Visual check
    import napari

    viewer = napari.Viewer()
    viewer.add_image(fixed, name="View 0 (fixed)", colormap="cyan", blending="additive")
    viewer.add_image(
        registered,
        name="View 1 (registered MI)",
        colormap="magenta",
        blending="additive",
    )
    napari.run()

def zarr_overwrite(path: str, data):
    shutil.rmtree(path, ignore_errors=True)
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    zarr.save(path, data)

def test_cached():
    cfg = ConfigModel.from_file()

    deskewed = zarr.open("data/processed/deskewed.zarr", mode="r")
    deskewed_v0 = deskewed[0, 0, ...]
    deskewed_v1 = deskewed[0, 1, ...]

    fixed, registered = register_views(deskewed_v0, deskewed_v1, cfg)

    zarr_overwrite("data/final/fixed.zarr", fixed)
    zarr_overwrite("data/final/registered.zarr", registered)

    visualize_registration(fixed, registered)


if __name__ == "__main__":
    test_cached()
