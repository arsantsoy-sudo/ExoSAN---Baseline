"""Шаг 05. Phase folding и бининг Global/Local, без повторного BLS."""
import numpy as np
from config import PROCESSED_DIR, BLS_DIR, FEATURES_DIR, REPORTS, GLOBAL_N, LOCAL_N, VERSION, BANDS
from stage_tools import args_for_stage, run_stage, save_npz, file_hash

def median_bins(x, y, left, right, n):
    """Делим заданный диапазон на n интервалов. В каждом берём медиану яркости. Пустой бин: поток 0, маска 0; наблюдаемый: маска 1. Возвращаем (n,2)."""
    # Определяем, в какой бин попала каждая точка.
    idx = np.floor((x - left) * n / (right - left)).astype(int)
    use = (idx >= 0) & (idx < n) & np.isfinite(y)
    idx, y = (idx[use], y[use])
    # Пустой бин имеет нулевой поток И маску 0: отличаем его от реального нуля.
    vals = np.zeros(n, dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    if len(idx):
        # Сортировка по номеру бина, затем по яркости; вычисляем медианы.
        order = np.lexsort((y, idx))
        idx, y = (idx[order], y[order])
        counts = np.bincount(idx, minlength=n)
        starts = np.cumsum(counts) - counts
        good = counts > 0
        vals[good] = (y[starts[good] + (counts[good] - 1) // 2] + y[starts[good] + counts[good] // 2]) / 2
        mask[good] = 1
    return np.stack((vals, mask), axis=-1)

def fold_views(t, y, p, d, t0):
    """Переносим все времена в один период, центрируем на t0. Global: фаза [-0.5,0.5), Local: время в единицах длительности [-4,4)."""
    # Остаток от деления на период совмещает наблюдения разных циклов.
    delta = (t - t0 + p / 2) % p - p / 2
    return (median_bins(delta / p, y, -0.5, 0.5, GLOBAL_N), median_bins(delta / d, y, -4, 4, LOCAL_N))

def plot(kic, g, l, p):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for ax, view, lo, hi, name in zip(axes, (g, l), (-0.5, -4), (0.5, 4), ('Global', 'Local')):
        x = lo + (np.arange(len(view)) + 0.5) * (hi - lo) / len(view)
        ax.plot(x, np.where(view[:, 1] > 0, view[:, 0] * 1000000.0, np.nan), '.-', ms=2)
        ax.set(title=name, ylabel='ppm')
        ax.axvline(0, color='r', ls='--')
    fig.suptitle(f'KIC {kic}; P={p:.5f} d')
    fig.tight_layout()
    fig.savefig(REPORTS / f'phase_views_{kic}.png')
    plt.close(fig)

def main():
    """Считываем результаты шагов 03 и 04, проверяем связь версий, сохраняем два массива для CNN."""
    args = args_for_stage(__doc__).parse_args()

    def process(kic, args):
        source = PROCESSED_DIR / f'{kic}.npz'
        bls = BLS_DIR / f'{kic}.npz'
        target = FEATURES_DIR / f'{kic}.npz'
        upstream = file_hash(source) + repr(BANDS) + VERSION
        signature = file_hash(bls) + upstream + repr((GLOBAL_N, LOCAL_N))
        with np.load(bls, allow_pickle=False) as b:
            if str(b['signature']) != upstream or int(b['kepid']) != kic:
                raise ValueError('BLS устарел, повторите шаг 04')
            p, d, t0 = (float(b[key]) for key in ('period', 'duration', 't0'))
        if target.exists() and (not args.force):
            try:
                with np.load(target, allow_pickle=False) as z:
                    if str(z['signature']) == signature and int(z['kepid']) == kic and (z['global_view'].shape == (GLOBAL_N, 2)) and (z['local_view'].shape == (LOCAL_N, 2)):
                        if args.plot:
                            plot(kic, z['global_view'], z['local_view'], p)
                        return 'cached'
            except (OSError, ValueError, KeyError):
                pass
        with np.load(source, allow_pickle=False) as z:
            g, l = fold_views(z['time'], z['flux'], p, d, t0)
        save_npz(target, kepid=kic, version=VERSION, signature=signature, global_view=g, local_view=l, period=p, duration=d, t0=t0)
        if args.plot:
            plot(kic, g, l, p)
        return f'Global {g.shape}; Local {l.shape}; coverage {g[:, 1].mean():.1%}/{l[:, 1].mean():.1%}'
    run_stage('phase_views', args, process)
if __name__ == '__main__':
    main()
