from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="vision-defect-detection",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Vision-Based Defect Detection System for Manufacturing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/vision-defect-detection",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
   extras_require={
    "dev": [
        "pytest>=8.0.0",
        "black>=24.0.0",
        "flake8>=7.0.0",
    ],
    "gpu": [
        "torch>=2.8.0",
        "torchvision>=0.19.0",
    ],
    "edge": [
        "onnx>=1.16.0",
        "onnxruntime>=1.18.0",
        "openvino>=2024.0",
    ]
},
    entry_points={
        "console_scripts": [
            "defect-detector=src.inference.real_time_detector:main",
            "train-model=scripts.train_model:main",
            "evaluate-model=scripts.evaluate_model:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.txt"],
    },
)
