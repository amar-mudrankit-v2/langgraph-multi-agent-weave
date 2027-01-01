"""Publish the golden dataset to Weave as a versioned dataset.

    WANDB_PROJECT=<entity>/<project> python evals/publish_dataset.py

Weave keeps every version: publishing an unchanged file gives back the same
version, and an edited file gives a new one, so each evaluation records
exactly which questions it ran on.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset  # noqa: E402

DATASET_NAME = "golden-support-questions"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT"), help="W&B <entity>/<project>")
    args = parser.parse_args()
    if not args.project:
        parser.error("set WANDB_PROJECT or pass --project")

    rows = dataset.load()
    os.environ.setdefault("WANDB_ERROR_REPORTING", "false")
    import weave

    weave.init(args.project, settings={"implicitly_patch_integrations": False})
    ref = weave.publish(weave.Dataset(name=DATASET_NAME, rows=dataset.as_weave_rows(rows)))
    print(f"Published {len(rows)} rows: {ref.uri()}")


if __name__ == "__main__":
    main()
