"""Run only the pinned OpenMP policy and observe a fresh Linux process."""

import enum
import glob
import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
import textwrap
from pathlib import Path

CPU_HASH = {
    "base": "474077a88d2f34bc5879c0ad392acc2a3e0add9d21a5178cbe422affc21c7ce5",
    "fixed": "159c37c7ba32bc0b6d8312a1fa74229dfe4ea4fb33f65846e7f3bc57ea870172",
}
INTERFACE_HASH = "30621ac1216ca9f41eecdfaad4ab0f8f3e62910950a17bcd42ce29d793728913"
GOMP_HASH = "6cc89a8e35a7ffb26fd998fd0b99bc080c25b16aac064ca1513122d495857e96"


def checked_source(path, expected):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected source {path}: {digest}")
    print(f"{digest}  {path}", flush=True)
    return data.decode()


def prepare(base, fixed):
    policies = {}
    for variant, root in (("base", base), ("fixed", fixed)):
        cpu = checked_source(root / "cpu.py", CPU_HASH[variant])
        interface = checked_source(root / "interface.py", INTERFACE_HASH)
        start = cpu.index('        ld_preload_str = os.getenv("LD_PRELOAD", "")')
        stop = cpu.index("        # LD_PRELOAD libtcmalloc", start)
        policies[variant] = textwrap.dedent(cpu[start:stop])

    needle = "        CpuArchEnum.RISCV,\n"
    assert policies["fixed"].count(needle) == 1
    assert policies["fixed"].replace(needle, "") == policies["base"]
    start = interface.index("class CpuArchEnum(enum.Enum):")
    stop = interface.index("class DeviceCapability(", start)
    detector = interface.index("    @classmethod\n    def get_cpu_architecture(")
    end = interface.index("    @classmethod", detector + 1)
    # Retain the original enum and classmethod inside a minimal class body.
    detection = interface[start:stop] + "class Platform:\n" + interface[detector:end]
    return {name: detection + "\n" + src for name, src in policies.items()}


def mapped_gomp():
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[-1]).name.startswith("libgomp"):
            paths.add(str(Path(fields[-1]).resolve(strict=True)))
    return sorted(paths)


def child():
    assert "torch" not in sys.modules
    initial = Path("/proc/self/environ").read_bytes().split(b"\0")
    preload = [os.fsdecode(x[11:]) for x in initial if x.startswith(b"LD_PRELOAD=")]
    before = mapped_gomp()
    import torch

    assert torch.__version__ == "2.14.0+cpu"
    value = torch.arange(8, dtype=torch.float32).square().sum().item()
    assert value == 140.0
    print(
        json.dumps(
            {
                "startup": preload,
                "before": before,
                "after": mapped_gomp(),
                "sum_squares": value,
                "torch": torch.__version__,
            }
        )
    )


def verify(data, expected):
    assert data["startup"] == ([str(expected)] if expected else []), data
    assert data["before"] == ([str(expected.resolve())] if expected else []), data
    if expected:
        assert str(expected.resolve()) in data["after"], data
    assert data["sum_squares"] == 140.0 and data["torch"] == "2.14.0+cpu", data


def main():
    assert sys.platform == "linux" and platform.machine() == "riscv64"
    assert "LD_PRELOAD" not in os.environ
    policies = prepare(Path("base"), Path("fixed"))
    import torch

    scope = {"enum": enum, "platform": platform, "glob": glob, "os": os, "torch": torch}
    bundled = Path(torch.__file__).parent / "lib/libgomp.so.1"
    system = Path("/usr/lib/riscv64-linux-gnu/libgomp.so.1")
    assert system.is_file() and not bundled.samefile(system)
    assert hashlib.sha256(bundled.read_bytes()).hexdigest() == GOMP_HASH
    print(f"machine={platform.machine()} torch={torch.__file__}")
    print(f"bundled_sha256={GOMP_HASH} system={system.resolve()}", flush=True)
    cases = [
        ("base", None, None),
        ("fixed", None, bundled),
        ("fixed", system, system),
    ]
    for variant, initial, expected in cases:
        os.environ.pop("LD_PRELOAD", None)
        if initial:
            os.environ["LD_PRELOAD"] = str(initial)
        script = Path(variant) / "preload.py"
        script.write_text(policies[variant])
        state = runpy.run_path(str(script), init_globals=scope)
        assert state["cpu_architecture"] == state["CpuArchEnum"].RISCV
        actual = os.getenv("LD_PRELOAD")
        assert actual == (str(expected) if expected else None), (variant, actual)
        raw = subprocess.check_output(
            [sys.executable, "-I", __file__, "--child"], text=True, timeout=300
        )
        data = json.loads(raw)
        print(f"{variant} initial={initial} result={data}", flush=True)
        verify(data, expected)
    print("PASS: RISC-V policy block and loader only, no vLLM worker or model.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if sys.argv[1:] == ["--child"]:
        child()
    else:
        main()
