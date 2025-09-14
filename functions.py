import numpy as np
import warnings

from typing import Tuple


def rowwise_chebyshev(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.max(np.abs(x - y), axis=1)


def delay_embedding(data, emb_dim: int, lag: int = 1) -> np.ndarray:
    data = np.asarray(data)
    if emb_dim < 1 or lag < 1:
        raise ValueError('emb_dim and lag must be positive integers.')
    min_len = (emb_dim - 1) * lag + 1
    n = len(data)
    if n < min_len:
        raise ValueError(f'cannot embed data of length {n} with emb_dim={emb_dim} and lag={lag}, need >= {min_len}')
    m_windows = n - min_len + 1
    idx_base = np.arange(emb_dim) * lag # shape (emb_dim,)
    starts = np.arange(m_windows).reshape((-1, 1)) # (m_windows, 1)
    indices = starts + idx_base.reshape((1, -1)) # (m_windows, emb_dim)
    return data[indices]


def lyap_e_len(emb_dim: int, matrix_dim: int, min_nb: int, min_tsep: int) -> int:
    step = (emb_dim - 1) // (matrix_dim - 1)
    min_len = emb_dim + step + 2 * min_tsep + min_nb
    return min_len


def ks_entropy(data, emb_dim: int = 10, matrix_dim: int = 4, 
               min_nb: int = None, min_tsep: int = 0, tau: float = 1.0) -> Tuple[np.ndarray, float]:
    '''
    Вычисление показателей Ляпунова и энтропии Колмгорова-Синая

    Параметры
    ---------
    data : array-like of float
        Скалярные точки данных.

    emb_dim : int
        Размерность вложения.

    matrix_dim : int
        Размерность матрицы. Требуется, чтобы (emb_dim - 1) делилось на (matrix_dim - 1).

    min_nb : int, optional
        Минимальное число соседей. По умолчанию: min(2 * matrix_dim, matrix_dim + 4).

    min_tsep : int, optional
        Минимальное временное разделение между двумя «соседями».

    tau : float, optional
        Шаг данных во времени.

    Возвращаемые значения
    ---------------------
    exponents : ndarray of float
        Массив из matrix_dim показателей Ляпунова. Положительные значения указывают на хаотичность системы.

    entropy : float
        Вычисленная энтропия.
    '''

    data = np.asarray(data, dtype=np.float64)
    n = len(data)
    if (emb_dim - 1) % (matrix_dim - 1) != 0:
        raise ValueError('emb_dim - 1 must be divisible by matrix_dim - 1')
    step = (emb_dim - 1) // (matrix_dim - 1)
    if min_nb is None:
        min_nb = min(2 * matrix_dim, matrix_dim + 4)
    if min_nb < 1:
        raise ValueError('min_nb must be >= 1')
    if min_tsep < 0:
        raise ValueError('min_tsep must be >= 0')

    min_len_needed = lyap_e_len(emb_dim=emb_dim, matrix_dim=matrix_dim, min_nb=min_nb, min_tsep=min_tsep)
    if n < min_len_needed:
        warnings.warn(
            f'{n} data points are not enough! For emb_dim={emb_dim}, matrix_dim={matrix_dim}, '
            f'min_tsep={min_tsep}, min_nb={min_nb} you need at least {min_len_needed} points.',
            RuntimeWarning,
        )

    max_start_inclusive = n - matrix_dim * step - 1
    if max_start_inclusive < 0:
        raise ValueError('Not enough data for requested matrix_dim and embedding/step.')
    data_slice_end = max_start_inclusive + (emb_dim - 1) + 1
    orbit = delay_embedding(data[:data_slice_end], emb_dim, lag=1)
    L_orbit = len(orbit)
    if L_orbit < min_nb:
        raise ValueError(f'Not enough orbit vectors ({L_orbit}) to find min_nb={min_nb} neighbors.')

    old_Q = np.eye(matrix_dim)
    lexp = np.zeros(matrix_dim, dtype=np.float64)
    lexp_counts = np.zeros_like(lexp)

    for i in range(L_orbit):
        diffs = rowwise_chebyshev(orbit, orbit[i])
        diffs[i] = np.inf 
        mask_from = max(0, i - min_tsep)
        mask_to = min(L_orbit, i + min_tsep + 1)
        diffs[mask_from:mask_to] = np.inf

        k = min_nb
        if k >= len(diffs):
            raise ValueError('min_nb too large for available candidate vectors.')
        kth_idxes = np.argpartition(diffs, k - 1)[:k]
        r = np.max(diffs[kth_idxes]) 
        if np.isinf(r):
            raise ValueError(
                f'Not enough valid neighbors for orbit index {i}: need min_nb={min_nb} at distance >= min_tsep'
            )

        neighbor_indices = np.nonzero(diffs <= r)[0]

        mat_X = np.vstack([data[j: j + matrix_dim * step : step] for j in neighbor_indices])
        center = data[i: i + matrix_dim * step: step]
        mat_X = mat_X - center

        if np.max(np.concatenate(([i], neighbor_indices))) + matrix_dim * step >= n:
            raise ValueError('Not enough data to follow selected orbit vectors for matrix_dim steps.')

        vec_beta = data[neighbor_indices + matrix_dim * step] - data[i + matrix_dim * step]

        a, *_ = np.linalg.lstsq(mat_X, vec_beta, rcond=None)

        T = np.zeros((matrix_dim, matrix_dim), dtype=np.float64)
        T[:-1, 1:] = np.eye(matrix_dim - 1)
        T[-1, :] = a

        mat_Q, mat_R = np.linalg.qr(T @ old_Q)
        diag = np.diag(mat_R)
        sign_diag = np.sign(diag)
        sign_diag[sign_diag == 0] = 1.0
        S = np.diag(sign_diag)
        mat_Q = mat_Q @ S
        mat_R = S @ mat_R

        old_Q = mat_Q
        diag_R = np.diag(mat_R)

        pos_idx = np.where(diag_R > 0)[0]
        if pos_idx.size > 0:
            with np.errstate(divide='ignore'):
                lexp_i = np.zeros_like(diag_R)
                lexp_i[pos_idx] = np.log(diag_R[pos_idx])
            lexp[pos_idx] += lexp_i[pos_idx]
            lexp_counts[pos_idx] += 1

    valid = lexp_counts > 0
    lexp[valid] = lexp[valid] / lexp_counts[valid]
    lexp[~valid] = np.inf 
    lexp = lexp / (tau * step)

    entropy = float(np.sum(lexp[lexp > 0]))

    return lexp, entropy