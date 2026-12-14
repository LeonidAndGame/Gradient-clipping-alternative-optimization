import numpy as np


def clip_scale(norm, clip):
    """
    Возвращает множитель, ограничивающий норму градиента заданным порогом
    """
    if clip is None:
        return 1.0
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError()
    if norm > clip:
        return clip / norm
    return 1.0


def gradient_descent(grad, U, V, alpha, clip=None):
    """
    Выполняет один шаг полного градиентного спуска по обеим матрицам
    """
    grad_U, grad_V = grad(U, V)
    norm_u = np.linalg.norm(grad_U)
    norm_v = np.linalg.norm(grad_V)
    norm = np.hypot(norm_u, norm_v)
    scale = clip_scale(norm, clip)
    step_size = alpha * scale
    U = U - step_size * grad_U
    V = V - step_size * grad_V
    clipped = 0
    if scale < 1:
        clipped = 1
    return U, V, clipped
