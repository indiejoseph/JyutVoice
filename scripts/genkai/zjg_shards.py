"""Print the zoengjyutgaai shard directories whose number mod M is in the kept residues: an interleaved subset that covers every work (the shards follow the order of the
source files, one work after another, so a consecutive range would be a single story).

    python zjg_shards.py <shards dir>                  # all shards
    python zjg_shards.py <shards dir> --mod 4 --keep 0 1   # shards 0, 1, 4, 5, 8, 9, ...
"""
import argparse
import os
import re


def select(names, mod=0, keep=()):
    """Shard directory names `shard_NNN` -> those kept, sorted by number (a name ending in .tmp is an unfinished shard and is never kept)."""
    out = []
    for n in names:
        m = re.fullmatch(r"shard_(\d+)", n)
        if m and (not mod or int(m.group(1)) % mod in keep):
            out.append((int(m.group(1)), n))
    return [n for _, n in sorted(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards_dir")
    ap.add_argument("--mod", type=int, default=0)
    ap.add_argument("--keep", type=int, nargs="*", default=[])
    a = ap.parse_args()
    if a.mod and not a.keep:
        raise SystemExit("--mod needs --keep")
    for n in select(os.listdir(a.shards_dir), a.mod, set(a.keep)):
        print(os.path.join(a.shards_dir, n))


if __name__ == "__main__":
    main()
