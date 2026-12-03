"""Перерисовать графики / CSV object_uq из сохранённых ``object_uq_results.pkl``.

Модель и данные не нужны (только numpy + matplotlib)::

    python muno/uncertainty/object_uq/plot_object_uq.py <папка прогона или задачи>
    # папка прогона не своя (например, root из docker) -- писать в другую:
    python muno/uncertainty/object_uq/plot_object_uq.py <папка прогона> --out <новая папка>
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

OBJECT_UQ_DIR = Path(__file__).resolve().parent
if str(OBJECT_UQ_DIR) not in sys.path:
    sys.path.insert(0, str(OBJECT_UQ_DIR))

from report import save_task_outputs, write_csv  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=None,
                   help="Куда писать графики и CSV (структура папок задач сохраняется); "
                        "по умолчанию -- рядом с pkl.")
    args = p.parse_args(argv)
    files = sorted(args.path.rglob("object_uq_results.pkl"))
    if not files:
        raise SystemExit(f"нет object_uq_results.pkl в {args.path}")
    rows = []
    for f in files:
        with open(f, "rb") as fh:
            result = pickle.load(fh)
        if result.get("status") != "ok":
            print(f"[skip] {f.parent.name}: {result.get('status')}")
            continue
        task_dir = f.parent if args.out is None else args.out / f.parent.relative_to(args.path)
        task_dir.mkdir(parents=True, exist_ok=True)
        rows += save_task_outputs(result, task_dir)
        print(f"[ok] {task_dir}")
    if len(files) > 1:
        write_csv(rows, (args.path if args.out is None else args.out) / "autocorr_L_all.csv")


if __name__ == "__main__":
    main()
