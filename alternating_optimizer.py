import numpy as np

from optimizer import clip_scale


def alternating_gradient_descent(grad_u, grad_v, U, V, alpha, clip=None):
    """
    Обновляет матрицу пользователей, затем вычисляет градиент по фильмам
    с учётом новых значений и обновляет матрицу фильмов
    """
    clipped = 0
    grad_U = grad_u(U, V)
    norm_u = np.linalg.norm(grad_U)
    scale_u = clip_scale(norm_u, clip)
    U = U - alpha * scale_u * grad_U
    if scale_u < 1:
        clipped += 1
    grad_V = grad_v(U, V)
    norm_v = np.linalg.norm(grad_V)
    scale_v = clip_scale(norm_v, clip)
    V = V - alpha * scale_v * grad_V
    if scale_v < 1:
        clipped += 1
    return U, V, clipped
