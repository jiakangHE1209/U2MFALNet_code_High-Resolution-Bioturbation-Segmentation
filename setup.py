from setuptools import setup, find_packages

setup(
    name="u2net-segmentation",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "numpy>=1.21.0",
        "matplotlib>=3.3.0",
        "Pillow>=8.0.0",
        "tqdm>=4.60.0",
        "opencv-python>=4.5.0",
    ],
    author="Your Name",
    author_email="your.email@example.com",
    description="U2-Net with FPN, LKA and ASPP for Image Segmentation",
    python_requires=">=3.7",
)