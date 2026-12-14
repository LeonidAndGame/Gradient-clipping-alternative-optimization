from time import perf_counter
import numpy as np
from huggingface_hub import HfFileSystem
from alternating_optimizer import alternating_gradient_descent
from optimizer import gradient_descent


def read(filename):
    """
    Читает номера пользователей, номера фильмов и оценки
    """
    hub = HfFileSystem(token=False)
    path = f"datasets/includeno/movielens-100k/{filename}"
    with hub.open(path, "rb") as file:
        i, j, y = np.loadtxt(file, usecols=(0, 1, 2), dtype=int, unpack=True)

    users = i - 1
    movies = j - 1
    scores = y.astype(float)
    return users, movies, scores


def residual(U, V, data):
    """
    Вычисляет ошибку предсказания = скалярное произведение векторов пользователя и фильма минус .
    """
    i, j, y = data
    user_vectors = U[i]
    movie_vectors = V[j]
    predictions = np.sum(user_vectors * movie_vectors, axis=1)
    return predictions - y


def block_grad(error, rows, cols, factors, n_rows):
    """
    Вычисляет градиент loss-а по одной матрице признаков
    """
    rank = factors.shape[1]
    gradient = np.zeros((n_rows, rank))
    for k in range(len(error)):
        i = rows[k]
        j = cols[k]
        gradient[i] += error[k] * factors[j]
    return gradient / len(error)


def train(step, U0, V0, data, alpha, clip, max_iter, *gradients):
    """
    Обучает модель и сохраняет историю функции потерь
    """
    U = U0.copy()
    V = V0.copy()
    error = residual(U, V, data)
    loss = 0.5 * np.mean(error ** 2)
    history = [loss]
    clipped = 0
    elapsed = 0.0
    for k in range(1, max_iter + 1):
        start = perf_counter()
        U, V, count = step(*gradients, U, V, alpha, clip)
        elapsed += perf_counter() - start
        clipped += count

        error = residual(U, V, data)
        loss = 0.5 * np.mean(error ** 2)
        history.append(loss)
        if not np.isfinite(loss):
            print(f"Остановка на итерации {k}/{max_iter}", flush=True)
            break
        if k == 1 or k % 10 == 0 or k == max_iter:
            progress = k / max_iter
            rmse = np.sqrt(2 * loss)
            print(
                f"Итерация {k}/{max_iter} ({progress:.0%})   "
                f"Потери — {loss:.6f}   "
                f"Ошибка на обучении — {rmse:.5f}   "
                f"Время шагов — {elapsed:.1f} с",
                flush=True,
            )
    return U, V, history, clipped, elapsed


def experiment(rank=10, alpha=50.0, clip=0.06, max_iter=120, seed=2025):
    """
    Основная часть, описана в README.md
    """
    print("Загрузка MovieLens 100K с Hugging Face…", flush=True)
    data = read("u1.base")
    test = read("u1.test")
    i, j, y = data
    m = i.max() + 1
    n = j.max() + 1
    rng = np.random.default_rng(seed)
    U0 = rng.normal(0, 0.1, (m, rank))
    V0 = rng.normal(0, 0.1, (n, rank))

    def grad(U, V):
        error = residual(U, V, data)
        grad_U = block_grad(error, i, j, V, m)
        grad_V = block_grad(error, j, i, U, n)
        return grad_U, grad_V

    def grad_u(U, V):
        error = residual(U, V, data)
        return block_grad(error, i, j, V, m)

    def grad_v(U, V):
        error = residual(U, V, data)
        return block_grad(error, j, i, U, n)

    methods = [
        ("Обычный без клиппинга", gradient_descent, None, (grad,)),
        ("Обычный с клиппингом", gradient_descent, clip, (grad,)),
        ("Альтернативный без клиппинга", alternating_gradient_descent, None, (grad_u, grad_v)),
        ("Альтернативный с клиппингом", alternating_gradient_descent, clip, (grad_u, grad_v)),
    ]

    movie_counts = np.bincount(j, minlength=n)
    test_movies = test[1]
    test_ratings = test[2]
    unseen = movie_counts[test_movies] == 0
    mean_rating = y.mean()
    print(f"MovieLens 100K   Обучение — {len(y)} оценок   Тест — {len(test_ratings)} оценок")
    print(f"Ранг — {rank}   Шаг — {alpha}   Порог клиппинга — {clip}   Итераций — {max_iter}")

    results = {}
    summary = []
    for number, method in enumerate(methods, start=1):
        label, step, threshold, gradients = method
        print(f"\n[{number}/{len(methods)}] {label}", flush=True)
        U, V, history, count, elapsed = train(
            step, U0, V0, data, alpha, threshold, max_iter, *gradients
        )
        results[label] = history
        error = residual(U, V, test)
        error[unseen] = mean_rating - test_ratings[unseen]
        train_rmse = np.sqrt(2 * history[-1])
        test_mse = np.mean(error ** 2)
        test_rmse = np.sqrt(test_mse)

        ratio = "—"
        if threshold is not None:
            iterations_done = len(history) - 1
            checks = iterations_done * len(gradients)
            ratio = f"{count}/{checks}"

        row = f"{label:<29}{train_rmse:10.5f}{test_rmse:10.5f}"
        row += f"{ratio:>13}{elapsed:11.3f}"
        summary.append(row)

    print("\nСреднеквадратичная ошибка и время работы")
    print(f"{'Градиентный спуск':<29}{'Обучение':>10}{'Тест':>10}{'Клиппинг':>13}{'Время, с':>11}")
    for row in summary:
        print(row)

    iterations = np.linspace(0, max_iter, 7, dtype=int)
    iterations = np.unique(iterations)
    print("\nФункция потерь на обучающей выборке по итерациям")
    header = f"{'Градиентный спуск':<29}"
    for k in iterations:
        header += f"{k:>10}"
    print(header)

    for label, history in results.items():
        row = f"{label:<29}"
        for k in iterations:
            if k < len(history):
                row += f"{history[k]:10.6f}"
            else:
                row += f"{'—':>10}"
        print(row)


experiment()
