"""Local laptop utilities for JagX Intelligence."""
from __future__ import annotations
import argparse, os, platform, shutil, sys
from pathlib import Path

def available_memory_gib() -> float | None:
    """Best-effort physical memory detection without third-party packages."""
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
        if sys.platform == "darwin":
            import subprocess
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2)
            return round(int(raw.strip()) / 1024**3, 2)
        if sys.platform == "win32":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullAvailPhys / 1024**3, 2)
    except (OSError, ValueError, IndexError, ImportError):
        return None
    return None

def hardware_report() -> dict:
    memory = available_memory_gib()
    if memory is None:
        profile = "memory unknown — use the smallest model and monitor resource use"
    elif memory < 6:
        profile = "low-memory — use the included nano smoke-test model only"
    elif memory < 12:
        profile = "entry-level — small quantized models may fit, depending on runtime and context"
    elif memory < 24:
        profile = "mid-range — check model-specific RAM and VRAM requirements"
    else:
        profile = "higher-memory — larger local models may be possible; check GPU/VRAM requirements"
    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "cpu_threads": os.cpu_count() or 1,
        "available_memory_gib": memory,
        "profile": profile,
        "checkpoint_exists": Path(os.environ.get("JAGX_CHECKPOINT", "runs/jagx-nano-2.6m/checkpoint.pt")).is_file(),
        "tokenizer_exists": Path(os.environ.get("JAGX_TOKENIZER", "data/processed/tokenizer.json")).is_file(),
        "free_disk_gib": round(shutil.disk_usage(Path.cwd()).free / 1024**3, 2),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Run and inspect JagX locally on this laptop.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--doctor", action="store_true", help="show laptop compatibility and local model status")
    actions.add_argument("--chat", action="store_true", help="start an offline command-line chat")
    actions.add_argument("--serve", action="store_true", help="serve the local model on this computer only")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    report = hardware_report()
    print("JagX Intelligence — Local Laptop Check")
    for key, value in report.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    if args.chat:
        if not report["checkpoint_exists"] or not report["tokenizer_exists"]:
            raise SystemExit("Local model files missing. Run the setup commands in docs/LOCAL_INSTALL.md.")
        from .cli import main as cli_main
        sys.argv = ["jagx.cli", "--interactive"]
        cli_main()
    elif args.serve:
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            raise SystemExit("Local mode only binds to this computer; remote/LAN exposure is disabled.")
        if not report["checkpoint_exists"] or not report["tokenizer_exists"]:
            raise SystemExit("Local model files missing. Run the setup commands in docs/LOCAL_INSTALL.md.")
        import uvicorn
        os.environ["JAGX_ENABLE_LOCAL_TOOLS"] = "1"
        print(f"Starting local JagX server at http://{args.host}:{args.port}")
        uvicorn.run("jagx.server:app", host=args.host, port=args.port, reload=False)
    else:
        print("\nLocal inference works offline after dependencies and model files are installed.")
        print("The included 3.15M nano model is a technical smoke-test, not a capable general assistant.")
        print("See docs/LOCAL_INSTALL.md for Windows, macOS and Linux setup.")

if __name__ == "__main__":
    main()
