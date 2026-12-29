"""用标准库检查配套的三份权重，无需加载 PyTorch。"""
from hashlib import file_digest
from pathlib import Path
import sys


def main():
    directory = Path(__file__).resolve().parents[1] / "weights"
    failed = False
    for entry in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, filename = entry.split(maxsplit=1)
        path = directory / filename
        if not path.is_file():
            print(f"缺失 {filename}")
            failed = True
            continue
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if expected != actual:
            print(f"版本不符 {filename}  {actual}")
            failed = True
        else:
            print(f"通过 {filename}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
