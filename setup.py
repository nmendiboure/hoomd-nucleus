from setuptools import setup, find_packages

setup(
    name             = "hoomd-nucleus",
    version          = "0.1.0",
    author           = "Nicolas Mendiboure",
    python_requires  = ">=3.11",
    license          = "GPLv3",
    package_dir      = {"": "src"},
    packages         = find_packages(where="src"),
    entry_points     = {
        "console_scripts": [
            "nucleus=nucleus.commands:main",
        ],
    },
)
