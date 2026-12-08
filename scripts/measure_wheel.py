"""Report installed and compressed wheel sizes without importing the package."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wheel", type=Path)
args = parser.parse_args()
with zipfile.ZipFile(args.wheel) as archive:
    members = archive.infolist()
    extensions = [m for m in members if m.filename.endswith((".so", ".pyd", ".dylib"))]
    print(
        json.dumps(
            {
                "wheel": args.wheel.name,
                "sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
                "measurement_host": platform.platform(),
                "wheel_bytes": args.wheel.stat().st_size,
                "installed_payload_bytes": sum(m.file_size for m in members),
                "extensions": {
                    m.filename: {
                        "installed_bytes": m.file_size,
                        "compressed_bytes": m.compress_size,
                    }
                    for m in extensions
                },
            },
            indent=2,
        )
    )
