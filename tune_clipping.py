from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from huggingface_hub import HfFileSystem
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from alternating_optimizer import alternating_gradient_descent
from optimizer import gradient_descent


def read(hub, filename):
    """
    Читает из MovieLens 100K номера пользователей, фильмов и их оценки
    """
    path = f"datasets/includeno/movielens-100k/{filename}"
    with hub.open(path, "rb") as file:
        i, j, y = np.loadtxt(file, usecols=(0, 1, 2), dtype=int, unpack=True)

    users = i - 1
    movies = j - 1
    scores = y.astype(float)
    return users, movies, scores


def fit_and_score(data, validation, U0, V0, step, alpha, clip, max_iter):
    """
    Обучает модель из общей начальной точки и возвращает
    ошибку на test и число срабатываний клиппинга
    """
    i, j, y = data
    U = U0.copy()
    V = V0.copy()
    shape = (len(U), len(V))

    def errors(U, V):
        user_vectors = U[i]
        movie_vectors = V[j]
        predictions = np.sum(user_vectors * movie_vectors, axis=1)
        values = predictions - y
        indices = (i, j)
        return coo_matrix((values, indices), shape=shape)

    def grad(U, V):
        E = errors(U, V)
        grad_U = (E @ V) / len(y)
        grad_V = (E.T @ U) / len(y)
        return grad_U, grad_V

    def grad_u(U, V):
        E = errors(U, V)
        return (E @ V) / len(y)

    def grad_v(U, V):
        E = errors(U, V)
        return (E.T @ U) / len(y)

    clipped = 0
    for _ in range(max_iter):
        if step is gradient_descent:
            U, V, count = step(grad, U, V, alpha, clip)
        else:
            U, V, count = step(grad_u, grad_v, U, V, alpha, clip)
        clipped += count

        valid_U = np.isfinite(U).all()
        valid_V = np.isfinite(V).all()
        if not valid_U or not valid_V:
            return np.nan, clipped

    users, movies, ratings = validation
    user_vectors = U[users]
    movie_vectors = V[movies]
    predictions = np.sum(user_vectors * movie_vectors, axis=1)

    user_counts = np.bincount(i, minlength=len(U))
    movie_counts = np.bincount(j, minlength=len(V))
    new_users = user_counts[users] == 0
    new_movies = movie_counts[movies] == 0
    unseen = new_users | new_movies
    predictions[unseen] = y.mean()

    error = predictions - ratings
    mse = np.mean(error ** 2)
    rmse = np.sqrt(mse)
    return rmse, clipped


def search(data, validation, U0, V0, step, thresholds, alpha, max_iter):
    """
    Возвращает строку ошибок для одного шага
    """
    clips = [None]
    clips.extend(thresholds)
    scores = np.full(len(clips), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        for k, clip in enumerate(clips):
            rmse, count = fit_and_score(data, validation, U0, V0, step, alpha, clip, max_iter)
            if not np.isfinite(rmse):
                continue
            scores[k] = rmse
            if clip is not None and count == 0:
                scores[k:] = rmse
                break
    return scores


def grid_search(data, validation, U0, V0, methods, thresholds, alphas, max_iter, workers):
    """
    Перебирает шаги для каждого метода
    """
    shape = len(alphas), len(thresholds) + 1
    results = {}
    for label, step in methods:
        results[label] = np.full(shape, np.nan)

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        for row, alpha in enumerate(alphas):
            for label, step in methods:
                task = pool.submit(
                    search, data, validation, U0, V0, step, thresholds, alpha, max_iter
                )
                tasks[task] = (label, row)

        done = 0
        for task in as_completed(tasks):
            done += 1
            label, row = tasks[task]
            scores = task.result()
            results[label][row] = scores

            elapsed = perf_counter() - start
            tasks_left = len(tasks) - done
            remaining = elapsed * tasks_left / done

            if np.isfinite(scores).any():
                minimum = f"{np.nanmin(scores):.7f}"
            else:
                minimum = "нет конечных значений"
            print(f"[{done}/{len(tasks)}] {label}, шаг {alphas[row]:g}   "
                  f"Лучшая ошибка — {minimum}   Осталось примерно {remaining / 60:.1f} мин", flush=True)
    return results


def select_best(scores, alphas):
    """
    Для каждого столбца выбирает шаг с минимальной ошибкой
    """
    columns = scores.shape[1]
    steps = np.full(columns, np.nan)
    errors = np.full(columns, np.nan)

    for column in range(columns):
        best_error = np.inf
        for row, alpha in enumerate(alphas):
            error = scores[row, column]
            if np.isfinite(error) and error < best_error:
                best_error = error
                steps[column] = alpha
                errors[column] = error

    return steps, errors


def positive_grid(values):
    """
    Упорядочивает значения сетки и удаляет повторы
    """
    values = np.asarray(values, dtype=float)
    grid = np.unique(values)
    if len(grid) == 0:
        raise ValueError()
    for value in grid:
        if not np.isfinite(value) or value <= 0:
            raise ValueError()
    return grid


def save_plot(fig, axes, thresholds, filename):
    """
    Сохраняет рисунок рядом со скриптом
    """
    ticks = [thresholds[0]]
    for clip in thresholds[1:-1]:
        gap_from_previous = clip / ticks[-1]
        gap_to_end = thresholds[-1] / clip
        if gap_from_previous >= 1.6 and gap_to_end >= 1.6:
            ticks.append(clip)
    if len(thresholds) > 1:
        ticks.append(thresholds[-1])

    tick_labels = []
    for clip in ticks:
        tick_labels.append(f"{clip:g}")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ticks, tick_labels)
        ax.tick_params(axis="x", labelsize=9)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.set_xlabel("Порог клиппинга")
        ax.grid(alpha=0.23)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    folder = Path(__file__).resolve().parent
    output = folder / filename
    fig.savefig(output, dpi=200, facecolor="white")
    print(f"График сохранён в {output}", flush=True)


def plot_results(thresholds, results):
    """
    Для каждого метода показывает шаг с минимальной ошибкой
    """
    styles = [("#1264A3", "o", (0, (5, 3))), ("#BC4711", "s", (5, (5, 3)))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout="constrained")
    for ax, label, style in zip(axes, results, styles):
        steps, errors = results[label]
        color, marker, dash = style
        ax.set_title(f"{label} градиентный спуск", loc="left")
        ax.plot(thresholds, steps[1:], color=color, marker=marker, linewidth=1.8,
                markersize=5, label="С клиппингом")
        for k, clip in enumerate(thresholds, start=1):
            alpha = steps[k]
            if not np.isfinite(alpha):
                continue
            if k > 1 and alpha == steps[k - 1]:
                continue

            offset = 0
            if k > 1:
                offset = 12
            ax.annotate(f"{alpha:g}", (clip, alpha), xytext=(offset, 9),
                        textcoords="offset points", ha="center", color=color, weight="bold")
        if np.isfinite(steps[0]):
            ax.axhline(steps[0], color=color, linestyle=dash, linewidth=1.6,
                       label=f"Без клиппинга (α = {steps[0]:g})")
        ax.margins(x=0.06, y=0.12)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    axes[0].set_ylabel("Оптимальный шаг α")
    save_plot(fig, axes, thresholds, "optimal_alpha_vs_clipping.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.90, wspace=0.26)
    levels = []
    for label, style in zip(results, styles):
        steps, errors = results[label]
        color, marker, dash = style
        baseline = errors[0]
        scores = errors[1:]
        if np.isfinite(baseline):
            levels.append(baseline)
        for ax in axes:
            ax.plot(thresholds, scores, color=color, marker=marker, markersize=4,
                    linewidth=1.8, label=f"{label} с клиппингом")
            if np.isfinite(baseline):
                ax.axhline(baseline, color=color, linestyle=dash, linewidth=1.6,
                           label=f"{label} без клиппинга")
        if np.isfinite(scores).any():
            best = np.nanargmin(scores)
            best_clip = thresholds[best]
            best_error = scores[best]
            levels.append(best_error)
            for ax in axes:
                ax.scatter(best_clip, best_error, s=140, edgecolors=color,
                           facecolors="none", linewidths=2, zorder=5)
            axes[1].annotate(f"{best_clip:g}", (best_clip, best_error),
                             xytext=(0, -20), textcoords="offset points", ha="center",
                             color=color, weight="bold")

    if levels:
        low = min(levels)
        high = max(levels)
        spread = max(high - low, 0.0001)
        axes[1].set_ylim(low - spread * 0.25, high + spread * 0.55)
    axes[0].set_title("Все пороги", loc="left")
    axes[1].set_title("Область минимальных ошибок", loc="left")
    axes[0].set_ylabel("Минимальная RMSE на проверочной выборке")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.045))
    save_plot(fig, axes, thresholds, "rmse_vs_clipping.png")


def experiment(rank=10, alphas=None, max_iter=120, seed=2025, thresholds=None, workers=3):
    """
    Основная часть, описана в README.md
    """
    if alphas is None:
        alphas = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 200, 300]
    if thresholds is None:
        thresholds = [0.001, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04,
                      0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.15, 0.2]
    alphas = positive_grid(alphas)
    thresholds = positive_grid(thresholds)

    print("Загрузка MovieLens 100K с Hugging Face…", flush=True)
    hub = HfFileSystem(token=False)
    full = read(hub, "u1.base")
    i, j, y = full
    rng = np.random.default_rng(seed)
    m = i.max() + 1
    n = j.max() + 1
    U0 = rng.normal(0, 0.1, (m, rank))
    V0 = rng.normal(0, 0.1, (n, rank))

    split_rng = np.random.default_rng(seed)
    order = split_rng.permutation(len(y))
    split = len(y) // 10
    validation_indices = order[:split]
    train_indices = order[split:]
    validation = (i[validation_indices], j[validation_indices], y[validation_indices])
    data = (i[train_indices], j[train_indices], y[train_indices])
    print(f"Обучение — {len(y) - split} оценок   Проверка — {split} оценок")
    print(f"Ранг — {rank}   Итераций — {max_iter}   Шагов — {len(alphas)}   Порогов — {len(thresholds)}")

    methods = [("Обычный", gradient_descent), ("Альтернативный", alternating_gradient_descent)]
    scores = grid_search(data, validation, U0, V0, methods, thresholds, alphas, max_iter, workers)
    results = {}
    for label, matrix in scores.items():
        results[label] = select_best(matrix, alphas)

    print("\nОптимальные шаги и ошибки на проверочной выборке")
    header = f"{'Порог':>15}"
    for label in results:
        header += f"{label:>25}"
    print(header)

    clips = [None]
    clips.extend(thresholds)
    for k, clip in enumerate(clips):
        if clip is None:
            name = "Без клиппинга"
        else:
            name = f"{clip:g}"

        row = f"{name:>15}"
        for steps, errors in results.values():
            if np.isfinite(errors[k]):
                value = f"α = {steps[k]:g}, {errors[k]:.7f}"
            else:
                value = "—"
            row += f"{value:>25}"
        print(row)

    plot_results(thresholds, results)
    print("\nПроверка лучших комбинаций на тестовой выборке", flush=True)
    test = read(hub, "u1.test")
    for label, step in methods:
        steps, errors = results[label]
        best = None
        best_error = np.inf
        for k in range(1, len(errors)):
            if np.isfinite(errors[k]) and errors[k] < best_error:
                best = k
                best_error = errors[k]

        for k in (0, best):
            if k is None:
                print(f"{label} с клиппингом — все варианты разошлись на проверочной выборке.")
                continue
            if not np.isfinite(errors[k]):
                print(f"{label} без клиппинга — все варианты разошлись на проверочной выборке.")
                continue

            clip = clips[k]
            if clip is None:
                mode = "без клиппинга"
            else:
                mode = f"с порогом {clip:g}"

            with np.errstate(over="ignore", invalid="ignore"):
                rmse, _ = fit_and_score(full, test, U0, V0, step, steps[k], clip, max_iter)
            if np.isfinite(rmse):
                test_score = f"{rmse:.7f}"
            else:
                test_score = "метод разошёлся"
            print(f"{label} {mode}   Шаг — {steps[k]:g}   "
                  f"Проверка — {errors[k]:.7f}   Тест — {test_score}", flush=True)
    plt.show()


experiment()
