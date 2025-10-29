# Setup
## Installation
The dependency management is handled by [uv](https://docs.astral.sh/uv/).

To install it:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then to install the Python environment:
```bash
uv sync
```

### Configuration
[settings.yaml](settings.yaml) defines process settings such as the anisotropy scales and chunk sizes.

# Usage
To run the application:
```bash
uv run main.py <path to input dataset>
```

Deskewing result is stored at [data/processed/deskewed.zarr](data/processed/deskewed.zarr).

Registration result is stored at [data/final](data/final).

# Disclosures
### Scalability
I could only accelerate and distribute the computation in the deskewing step. Therefore the final results are downsampled (by scale configurable in settings) and presented for a single time point.

### Automation
The assignment of skew angle per view, as well as the skew axis, were determined via inspection and is hardcoded.

Parameters related to working memory are not

### AI usage
I used Claude Sonnet and Deep Seek as assistants to study the presented problems (Deskewing and Image Registration) and get familiarized with some of the suggested tools (napari, dask).
