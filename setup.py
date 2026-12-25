from setuptools import find_packages, setup

# Compatible ranges for installing into an existing environment. requirements.txt pins the exact versions
# the paper's results were reproduced with.
INSTALL_REQUIRES = [
    "torch>=2.0,<3",
    "torchvision>=0.15",
    "open_clip_torch>=3.0,<4",
    "torchmetrics>=1.0",
    "scipy>=1.10",
    "numpy>=1.24",
    "pandas>=2.0",
    "einops>=0.6",
    "safetensors>=0.4",
    "huggingface_hub>=0.23",
    "matplotlib",
    "pillow",
]

setup(
    name="xvec",
    version="0.1.0",
    description="Explainability vectors: transferring visual explainability to prediction-only ViTs",
    packages=find_packages(include=["xvec", "xvec.*"]),
    license="CC-BY-NC-4.0",
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
)
