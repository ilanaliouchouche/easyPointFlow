from setuptools import setup, find_packages


setup(
    name="easyPointFlow",
    version="0.1.0",
    description="Simple point flow project.",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "torch",
        "torchdiffeq",
    ],
)
