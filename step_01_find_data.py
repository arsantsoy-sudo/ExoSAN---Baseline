"""Поиск старых данных. Ничего не копирует и не меняет в старых папках."""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from config import FULL_ROOT, RAW_DIR, SOURCE_CATALOG, ROOT, REPORTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=FULL_ROOT)
    args = parser.parse_args()
    if not args.root.is_dir():
        raise FileNotFoundError(args.root)
    catalogs = []
    fit_dirs = Counter()
    kics = set()
    # Обходим дерево один раз; не открываем сами большие FITS.
    for folder, dirs, files in os.walk(args.root):
        dirs[:] = [d for d in dirs if d not in ('.venv', 'venv', '.git', '__pycache__', 'node_modules')]
        for name in files:
            path = Path(folder) / name
            if name.lower().endswith('.csv') and not path.is_relative_to(ROOT):
                try:
                    with path.open(encoding='utf-8-sig', newline='') as f:
                        reader = csv.DictReader(f)
                        cols = reader.fieldnames or []
                        count = sum(1 for _ in reader) if {'kepid','class_label','split'} <= set(cols) else ''
                    catalogs.append((str(path), count, '|'.join(cols)))
                except (OSError, UnicodeError, csv.Error):
                    continue
            if name.lower().startswith('kplr') and name.lower().endswith('_llc.fits'):
                prefix = name.split('-')[0][4:]
                if prefix.isdigit():
                    kics.add(int(prefix))
                    # Обычно файл лежит внутри папки продукта kplr..., группируем по её родителю.
                    parent = path.parent.parent if path.parent.name.startswith('kplr') else path.parent
                    fit_dirs[str(parent)] += 1
    REPORTS.mkdir(parents=True, exist_ok=True)
    with (REPORTS / 'found_catalogs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f); w.writerow(['path','split_catalog_rows','columns']); w.writerows(catalogs)
    with (REPORTS / 'found_fits_locations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f); w.writerow(['folder','fits_count']); w.writerows(fit_dirs.most_common())
    print('Настройки config.py:')
    print('RAW_DIR:', RAW_DIR, '| exists:', RAW_DIR.is_dir())
    print('SOURCE_CATALOG:', SOURCE_CATALOG, '| exists:', SOURCE_CATALOG.is_file())
    print('Найдено FITS:', sum(fit_dirs.values()), '| уникальных KIC:', len(kics))
    for path, n in fit_dirs.most_common(10): print(n, path)
    for path, n, cols in catalogs:
        if n != '': print('Split catalog:', n, path)
    print('Полный список:', REPORTS)

if __name__ == '__main__':
    main()
