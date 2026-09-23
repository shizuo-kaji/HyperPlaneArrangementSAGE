"""Build hook for the Hyperplane Arrangements Sage package.

All static metadata lives in ``pyproject.toml``; this file exists only to
compile the optional C++ minimal-region solver during the build.  Failure to
compile is not fatal -- ``CppGreedyCutAllSolver`` reports a clear error at call
time, and the pure-Python ``GreedyCutAllSolver`` always works.
"""
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent
CPP_DIR = ROOT / "src" / "hyperplane_arrangements" / "cpp" / "minimal_region"


class CustomBuildPy(build_py):
    def run(self):
        if (CPP_DIR / "Makefile").exists():
            try:
                print("Attempting to compile the optional C++ solver...")
                subprocess.run(["make", "-C", str(CPP_DIR)], check=True)
                print("Successfully compiled the C++ solver.")
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"Warning: failed to compile the optional C++ solver: {exc}")
                print("The pure-Python GreedyCutAllSolver remains available.")

        super().run()


setup(cmdclass={"build_py": CustomBuildPy})
