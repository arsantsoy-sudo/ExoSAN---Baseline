"""Шаг 04. Слепой поиск одного лучшего периода по очищенной кривой."""
import numpy as np
from config import PROCESSED_DIR, BLS_DIR, BANDS, VERSION
from stage_tools import args_for_stage, run_stage, save_npz, file_hash

def events(t, p, d, t0):
    """Считаем циклы с минимум двумя наблюдениями внутри предполагаемого транзита. Это покрытие, а не доказательство реального события."""
    delta = (t - t0 + p / 2) % p - p / 2
    cycle = np.rint((t[np.abs(delta) < d / 2] - t0) / p).astype(int)
    return int(np.sum(np.unique(cycle, return_counts=True)[1] >= 2))

def bls_top1(t, y, e):
    """Оцениваем шум по соседним точкам, создаём BLS с весами. Ищем по четырём частотным сеткам, уточняем максимум каждой. Выбираем самый сильный допустимый пик; приоритет гипотезам с >=3 наблюдаемыми циклами. Каталожный период не используется."""
    from astropy.timeseries import BoxLeastSquares
    # Разности соседних измерений позволяют оценить кратковременный шум.
    delta = np.diff(y)[(np.diff(t) > 0) & (np.diff(t) < 0.05)]
    noise = 1.4826 * np.median(np.abs(delta - np.median(delta))) / np.sqrt(2) if len(delta) else np.std(y)
    # BLS получает относительный поток и нижнюю границу ошибок.
    model = BoxLeastSquares(t, y, dy=np.maximum(e, max(float(noise), 1e-07)))
    candidates = []
    for low, high, n, durations in BANDS:
        # Равномерная сетка частот, а не периодов. P = 1/f.
        freq = np.linspace(1 / high, 1 / low, n)
        df = freq[1] - freq[0]
        # Грубый поиск наиболее значимого прямоугольного падения потока.
        coarse = model.power(1 / freq, durations, objective='snr', method='fast')
        if not np.isfinite(coarse.power).any():
            continue
        k = int(np.nanargmax(np.where(np.isfinite(coarse.power), coarse.power, np.nan)))
        f0 = 1 / float(coarse.period[k])
        # Уточняем период вокруг максимума грубой сетки.
        fine = np.linspace(max(1 / high, f0 - 8 * df), min(1 / low, f0 + 8 * df), 241)
        result = model.power(1 / fine, durations, objective='snr', method='fast', oversample=10)
        valid = np.isfinite(result.power) & np.isfinite(result.depth) & (result.depth > 0)
        if not valid.any():
            continue
        k = int(np.argmax(np.where(valid, result.power, -np.inf)))
        p, d, t0, depth, snr = (float(getattr(result, name)[k]) for name in ('period', 'duration', 'transit_time', 'depth', 'depth_snr'))
        if not all(np.isfinite([p, d, t0, depth, snr])) or not 0 < d < p:
            continue
        candidates.append((snr, p, d, t0, depth, events(t, p, d, t0)))
    if not candidates:
        raise ValueError('No finite positive-depth BLS hypothesis')
    # Отдаём предпочтение покрытию минимум трёх циклов; слабые звёзды не удаляем.
    qualified = [c for c in candidates if c[-1] >= 3]
    return max(qualified or candidates, key=lambda c: c[0])

def main():
    """Сохраняем только параметры гипотезы; исходная кривая остаётся на шаге 03."""
    args = args_for_stage(__doc__).parse_args()

    def process(kic, args):
        source = PROCESSED_DIR / f'{kic}.npz'
        target = BLS_DIR / f'{kic}.npz'
        signature = file_hash(source) + repr(BANDS) + VERSION
        if target.exists() and (not args.force):
            try:
                with np.load(target, allow_pickle=False) as z:
                    if str(z['signature']) == signature and int(z['kepid']) == kic and all((key in z for key in ('period', 'duration', 't0', 'snr', 'depth', 'n_events'))):
                        return 'cached'
            except (OSError, ValueError, KeyError):
                pass
        with np.load(source, allow_pickle=False) as z:
            if int(z['kepid']) != kic:
                raise ValueError('wrong KIC')
            snr, p, d, t0, depth, n = bls_top1(z['time'], z['flux'], z['flux_err'])
        save_npz(target, kepid=kic, signature=signature, period=p, duration=d, t0=t0, depth=depth, snr=snr, n_events=n)
        return f'P={p:.6f} d; SNR={snr:.2f}; observed cycles={n}'
    if args.plot:
        print('BLS сохраняет числовые параметры; график фазовой кривой доступен на шаге 05.')
    run_stage('bls', args, process)
if __name__ == '__main__':
    main()
