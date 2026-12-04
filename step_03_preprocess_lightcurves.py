"""Шаг 03. FITS -> нормализованный поток -> detrending отдельных сегментов."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from config import RAW_DIR, PROCESSED_DIR, REPORTS, QUALITY_MASK, WINDOW_DAYS, GAP_DAYS, VERSION
from stage_tools import args_for_stage, run_stage, save_npz

def read_fits(path, kic):
    """Читаем TIME, PDCSAP_FLUX, ошибки и SAP_QUALITY. Проверяем KIC и квартал; отбрасываем плохие точки. Делим поток и ошибки на медиану файла."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        if int(h[0].header.get('KEPLERID', -1)) != int(kic):
            raise ValueError(f'Wrong KIC: {path}')
        a = h[1].data
        t, f, e = (np.asarray(a[n], dtype=float) for n in ('TIME', 'PDCSAP_FLUX', 'PDCSAP_FLUX_ERR'))
        quality = np.asarray(a['SAP_QUALITY'], dtype=np.int64)
        q = int(h[0].header.get('QUARTER', -1))
    if q < 0:
        raise ValueError(f'Missing quarter: {path}')
    # Булева маска: True только для пригодных наблюдений.
    use = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0) & (quality & QUALITY_MASK == 0)
    if use.sum() < 20:
        return None
    # Относительная яркость: медиана становится нулём, погрешность масштабируем так же.
    med = np.median(f[use])
    return (t[use], f[use] / med - 1, e[use] / med, np.full(use.sum(), q, dtype=int))

def detrend(t, f, q):
    """Разбиваем по смене квартала или разрыву >0.5 суток. Для каждого сегмента независимо строим медианный тренд (3 суток) и вычитаем его. Короткие сегменты пропускаем."""
    out = np.full(len(t), np.nan)
    # Индексы границ независимых сегментов: смена квартала или большой разрыв.
    cuts = np.r_[0, np.flatnonzero((np.diff(t) > GAP_DAYS) | (np.diff(q) != 0)) + 1, len(t)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 10:
            continue
        dt = np.diff(t[a:b])
        dt = dt[dt > 0]
        if not dt.size:
            continue
        # Переводим окно 3 суток в число точек; нечётный размер фильтра.
        w = max(5, int(round(WINDOW_DAYS / np.median(dt))) | 1)
        w = min(w, b - a if (b - a) % 2 else b - a - 1)
        # Удаляем медленный тренд, сохраняя остаточный сигнал.
        out[a:b] = f[a:b] - median_filter(f[a:b], size=w, mode='nearest')
    return out

def preprocess(paths, kic):
    """Объединяем файлы одной звезды, сортируем время, удаляем дубликаты, применяем detrending. Возвращаем time, flux_raw, flux, flux_err, quarter."""
    pieces = []
    for p in paths:
        item = read_fits(p, kic)
        if item is not None:
            pieces.append(item)
    if not pieces:
        raise ValueError('No usable long-cadence FITS')
    t, f, e, q = (np.concatenate([p[i] for p in pieces]) for i in range(4))
    # Сортируем все массивы одним индексом, чтобы данные оставались синхронными.
    order = np.argsort(t, kind='stable')
    t, f, e, q = (a[order] for a in (t, f, e, q))
    # Удаляем повторные временные метки из перекрывающихся файлов.
    unique = np.r_[True, np.diff(t) > 1e-08]
    t, f, e, q = (a[unique] for a in (t, f, e, q))
    y = detrend(t, f, q)
    ok = np.isfinite(y)
    t, f, y, e, q = (a[ok] for a in (t, f, y, e, q))
    if len(t) < 1000 or np.ptp(t) < 150:
        raise ValueError('Insufficient cadences or time span')
    return (t, f, y, e, q)

def make_index(root):
    """Один раз индексируем только long-cadence FITS по KIC из имени."""
    index = {}
    for p in sorted(Path(root).rglob('kplr*_llc.fits')):
        prefix = p.name.split('-')[0][4:]
        if prefix.isdigit():
            index.setdefault(int(prefix), []).append(p)
    return index

def plot(kic, t, raw, flux):
    """Диагностика первых 30 суток; полные данные остаются в NPZ."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
    use = t <= t[0] + 30
    for ax, y, title in zip(axes, (raw, flux), ('До detrending', 'После detrending')):
        ax.plot(t[use], y[use] * 1000000.0, '.', ms=2)
        ax.set(title=title, ylabel='ppm')
    axes[-1].set_xlabel('BKJD')
    fig.tight_layout()
    fig.savefig(REPORTS / f'preprocessing_{kic}.png')
    plt.close(fig)

def main():
    """Для каждой выбранной звезды создаём один NPZ с очищенной временной кривой."""
    parser = args_for_stage(__doc__)
    parser.add_argument('--raw', type=Path, default=RAW_DIR)
    args = parser.parse_args()
    if not args.raw.is_dir():
        raise FileNotFoundError(args.raw)
    index = make_index(args.raw)

    def process(kic, args):
        paths = index.get(kic, [])
        if not paths:
            raise FileNotFoundError(f'No FITS for KIC {kic}')
        target = PROCESSED_DIR / f'{kic}.npz'
        # Подпись кэша: пути, размеры, даты изменения FITS и настройки обработки.
        signature = hashlib.sha256(repr([(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths] + [VERSION, QUALITY_MASK, WINDOW_DAYS, GAP_DAYS]).encode()).hexdigest()
        if target.exists() and (not args.force):
            try:
                with np.load(target, allow_pickle=False) as z:
                    if str(z['signature']) == signature and int(z['kepid']) == kic and all((key in z for key in ('time', 'flux_raw', 'flux', 'flux_err', 'quarter'))):
                        if args.plot:
                            plot(kic, z['time'], z['flux_raw'], z['flux'])
                        return 'cached'
            except (OSError, ValueError, KeyError):
                pass
        t, raw, flux, e, q = preprocess(paths, kic)
        save_npz(target, kepid=kic, signature=signature, time=t, flux_raw=raw, flux=flux, flux_err=e, quarter=q)
        if args.plot:
            plot(kic, t, raw, flux)
        return f'{len(t)} cadences; {len(np.unique(q))} quarters'
    run_stage('preprocessing', args, process)
if __name__ == '__main__':
    main()
