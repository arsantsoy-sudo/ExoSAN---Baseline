"""Шаг 02. Проверка фиксированной выборки 6000 KIC и опциональный отбор по периодам."""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import math
from config import CLASSES, SPLITS, EXPECTED, SOURCE_CATALOG, CATALOG, PLANET_PERIODS

def read_rows(path):
    """Читаем CSV и проверяем метки, split и уникальность KIC во ВСЕХ выборках."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'kepid', 'class_label', 'split'} <= rows[0].keys():
        raise ValueError('Catalog needs kepid,class_label,split')
    for r in rows:
        r['kepid'] = str(int(r['kepid']))
        if int(r['kepid']) <= 0 or r['class_label'] not in CLASSES or r['split'] not in SPLITS:
            raise ValueError(f'Invalid row: {r}')
        if 'class_id' in r and int(r['class_id']) != CLASSES.index(r['class_label']):
            raise ValueError(f'Несовместимые class_id и class_label: {r}')
    if len({r['kepid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate KIC (including across splits)')
    return rows

def check_original(rows):
    """Проверяем исходные 6000 звёзд: 840/180/180 на каждый класс."""
    # Сравниваем распределение с исходным дизайном эксперимента.
    counts = Counter(((r['split'], r['class_label']) for r in rows))
    if counts != Counter({(s, c): EXPECTED[s] for s in SPLITS for c in CLASSES}):
        raise ValueError(f'Expected original 6000 with fixed class/split counts, got {counts}')

def digest(path):
    """SHA256 — отпечаток файла для проверки воспроизводимости."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_rows(path, rows):
    """Записываем новый CSV, не изменяя старый."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def scoped_rows(rows, period_file):
    """Оставляем planet-звезду, если хотя бы один определяющий её метку планетарный сигнал в диапазоне 1–150 суток. Не угадываем периоды по BLS."""
    periods = defaultdict(list)
    with Path(period_file).open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            p = float(r['period_days'])
            if not math.isfinite(p) or p <= 0:
                raise ValueError('Invalid period')
            periods[str(int(r['kepid']))].append(p)
    missing = [r['kepid'] for r in rows if r['class_label'] == 'planet' and r['kepid'] not in periods]
    if missing:
        raise ValueError(f'Missing planet periods: {len(missing)} (examples {missing[:5]})')
    keep, excluded = ([], [])
    for r in rows:
        p = periods.get(r['kepid'], [])
        if r['class_label'] == 'planet' and (not any((1 <= x <= 150 for x in p))):
            excluded.append({**r, 'reason': 'no_label_defining_planet_in_1_to_150_days', 'periods': ';'.join(map(str, p))})
        else:
            keep.append(r)
    return (keep, excluded)

def main():
    """Проверяем исходную таблицу, сохраняем копию и отчёт о любых исключениях."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=SOURCE_CATALOG)
    ap.add_argument('--out', default=CATALOG)
    ap.add_argument('--planet-periods', default=PLANET_PERIODS, help='Verified CSV kepid,period_days; all label-defining planet signals')
    a = ap.parse_args()
    rows = read_rows(a.source)
    check_original(rows)
    out = Path(a.out)
    if out.resolve() == Path(a.source).resolve():
        raise ValueError('Do not overwrite original catalog')
    excluded = []
    # Исключения делаем только при наличии проверенной таблицы периодов.
    if a.planet_periods:
        rows, excluded = scoped_rows(rows, a.planet_periods)
    save_rows(out, rows)
    ex = out.with_suffix('.excluded.csv')
    if excluded:
        save_rows(ex, excluded)
    elif ex.exists():
        ex.unlink()
    info = {'source_sha256': digest(a.source), 'catalog_sha256': digest(out), 'scope': '1-150 planet periods' if a.planet_periods else 'original 6000, period labels not checked', 'excluded': len(excluded), 'counts': {s: {c: sum((r['split'] == s and r['class_label'] == c for r in rows)) for c in CLASSES} for s in SPLITS}}
    # Исключения делаем только при наличии проверенной таблицы периодов.
    if a.planet_periods:
        info['periods_sha256'] = digest(a.planet_periods)
    out.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))
if __name__ == '__main__':
    main()
