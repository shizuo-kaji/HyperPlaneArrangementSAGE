"""Build the optional command-line chamber solver for the wheel's target platform."""
import subprocess
import sysconfig
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools before 70.1
    from wheel.bdist_wheel import bdist_wheel


SOLVER = Path("hyperplane_arrangements", "cpp", "minimal_region", "solver")


class BuildWithSolver(build_py):
    def run(self):
        super().run()
        # An editable install imports the sources directly; an ordinary build
        # compiles in its staging tree and leaves the checkout alone.
        root = self.get_package_dir("") if self.editable_mode else self.build_lib
        solver = Path(root) / SOLVER
        command = ["make", "-B", "-C", str(solver.parent)]
        platform = sysconfig.get_platform()
        if platform.startswith("macosx-"):
            # The wheel tag uses the interpreter's deployment target. The SDK
            # defaults to the build host's version, which can be much newer.
            _, version, arch = platform.split("-", 2)
            architectures = ["x86_64", "arm64"] if arch == "universal2" else [arch]
            flags = [f"-arch {architecture}" for architecture in architectures]
            flags.append(f"-mmacosx-version-min={version}")
            command.append("TARGET_ARCH=" + " ".join(flags))
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            # A stale binary from a different host must never be used.
            solver.unlink(missing_ok=True)
            self.warn(f"Building the optional C++ chamber solver failed: {exc}")

    def get_output_mapping(self):
        mapping = super().get_output_mapping()
        # Strict editable installs construct a link tree from this mapping.
        source = Path(self.get_package_dir("")) / SOLVER
        if self.editable_mode and source.is_file():
            mapping[str(Path(self.build_lib) / SOLVER)] = str(source)
        return mapping


class PlatformWheel(bdist_wheel):
    def run(self):
        if not self.skip_build:
            self.run_command("build")
        build_lib = Path(self.get_finalized_command("build_py").build_lib)
        self.root_is_pure = not (build_lib / SOLVER).is_file()
        # An interrupted wheel build or --keep-temp can leave a binary in the
        # archive tree even after a compiler-free build cleaned its own tree.
        for previous_solver in Path(self.bdist_dir).glob(f"**/{SOLVER.as_posix()}"):
            previous_solver.unlink()
        # Setuptools selects purelib for extension-free projects. Keep package
        # and executable together at the platlib root of the native wheel.
        self.reinitialize_command("install", reinit_subcommands=True).install_lib = "."
        super().run()

    def get_tag(self):
        # The solver is a standalone executable, independent of Python's ABI.
        _, _, platform = super().get_tag()
        return "py3", "none", platform


setup(cmdclass={"build_py": BuildWithSolver, "bdist_wheel": PlatformWheel})
