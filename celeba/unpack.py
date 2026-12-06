"""Unpack the distributed CelebA results into work/results/."""

import argparse
import os
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile


def unpack_results(source, destination):
    root = destination.resolve()
    bundles = sorted(source.glob("*.tar.xz"))
    if not bundles:
        raise SystemExit(f"No result bundles in {source}. Run git lfs pull after cloning.")

    written = existing = 0
    for bundle in bundles:
        with bundle.open("rb") as handle:
            if handle.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise SystemExit(f"{bundle} is an LFS pointer. Run git lfs pull.")
        with tarfile.open(bundle, "r:xz") as archive:
            members = archive.getmembers()
            for member in members:
                if not member.isfile() or not (root / member.name).resolve().is_relative_to(root):
                    raise SystemExit(f"Invalid member {member.name!r} in {bundle}")
            files = [(member, archive.extractfile(member).read()) for member in members]
        for member, data in files:
            target = root / member.name
            if target.exists() and target.read_bytes() != data:
                raise SystemExit(f"{target} differs from {bundle}. Unpack into a fresh results directory.")

        for member, data in files:
            target = root / member.name
            if target.exists():
                existing += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(data)
            try:
                # Cache signatures use the original nanosecond timestamps.
                modified = int(member.pax_headers.get("mtime_ns", member.mtime * 10**9))
                os.utime(temporary, ns=(modified, modified))
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            written += 1
        print(f"Unpacked {bundle}", flush=True)
    print(f"{written} files written, {existing} already present")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--destination", type=Path, default=Path("work/results"))
    args = parser.parse_args()
    unpack_results(args.source, args.destination)
