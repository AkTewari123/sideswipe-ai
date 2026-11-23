import statistics
import subprocess
from pathlib import Path

VIDEO_DIR = Path("./training")
DATA_DIR = Path("./data")  # expects ./data/{video_num}/data.jsonl
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv"}


def get_duration(path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def count_lines(path: Path) -> int:
    """Count non-empty lines in a .jsonl file (one JSON record per line)."""
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def format_hms(seconds: float) -> str:
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def sort_key(p: Path):
    """Sort numeric folder names numerically (2 before 10), others alphabetically."""
    name = p.parent.name
    return (0, int(name)) if name.isdigit() else (1, name)


# ---------------- Videos ----------------
print("=== Videos ===")
times = []
for f in sorted(VIDEO_DIR.rglob("*")):  # use .glob("*") to skip subfolders
    if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
        try:
            d = get_duration(f)
            times.append(d)
            print(f"{format_hms(d)}  {f.name}")
        except (subprocess.CalledProcessError, ValueError):
            print(f"[skipped] could not read duration: {f.name}")

if times:
    total = sum(times)
    print(
        f"\n{len(times)} videos, total length: {format_hms(total)} ({total:.2f} seconds)"
    )
    print(
        f"median video length: {format_hms(statistics.median(times))}, "
        f"mean video length: {format_hms(statistics.mean(times))}"
    )
else:
    print("No videos found.")

# ---------------- data.jsonl files ----------------
print("\n=== data.jsonl ===")
line_counts = []
for f in sorted(DATA_DIR.glob("*/data.jsonl"), key=sort_key):
    try:
        n = count_lines(f)
        line_counts.append(n)
        print(f"{n:>8} lines  {f.parent.name}/data.jsonl")
    except (OSError, UnicodeDecodeError) as e:
        print(f"[skipped] could not read {f}: {e}")

if line_counts:
    print(f"\n{len(line_counts)} files, total lines: {sum(line_counts)}")
    print(
        f"mean lines per file: {statistics.mean(line_counts):.1f}, "
        f"median lines per file: {statistics.median(line_counts)}, "
        f"min: {min(line_counts)}, max: {max(line_counts)}"
    )
else:
    print(f"No data.jsonl files found under {DATA_DIR}/*/")
