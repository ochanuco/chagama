"""Commit a trained version's weights and record to a branch of its Hugging Face repo.

Runs in the training venv, which has huggingface_hub. The write token comes
from the HF_TOKEN environment variable, never from the command line. Prints
one JSON line, {"oid": <commit>}.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--base", default="main")
    parser.add_argument("--message", required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_branch(args.repo, branch=args.branch, revision=args.base, exist_ok=True)
    commit = api.create_commit(
        args.repo, revision=args.branch, commit_message=args.message,
        operations=[CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
                    for path in args.files])
    print(json.dumps({"oid": commit.oid}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
