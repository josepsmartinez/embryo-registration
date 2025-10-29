import argparse
from os import PathLike

from dask import array as da

from deskewer_gpu import deskew_dataset, save_deskewed_dataset
from registration_simple import register_views, zarr_overwrite
from settings import ConfigModel


def register_dataset(dataset_path: PathLike):
    dataset = da.from_zarr(dataset_path)
    cfg = ConfigModel.from_file()

    # Deskewing
    deskewed = deskew_dataset(dataset, cfg)
    save_deskewed_dataset(deskewed, "data/processed/deskewed.zarr")

    # Registration
    fixed, registered = register_views(deskewed[0, 0, ...], deskewed[0, 1, ...], cfg)

    zarr_overwrite("data/final/fixed.zarr", fixed)
    zarr_overwrite("data/final/registered.zarr", registered)
    print("Saved registered views at data/final")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="Path to input dataset")
    args = parser.parse_args()

    register_dataset(args.dataset)


if __name__ == "__main__":
    main()
