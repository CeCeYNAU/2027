import json
from pathlib import Path
from typing import Iterable, Mapping, Union


def precompute_retrieval(
    records: Iterable[Mapping[str, object]],
    output_path: Union[str, Path],
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    return path
