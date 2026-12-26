import numpy as np


def quasihole_polynomial(z, eta_group):
    """Evaluate the quasihole polynomial and its holomorphic derivative."""
    value = np.ones_like(z, dtype=complex)
    derivative = np.zeros_like(z, dtype=complex)

    for eta_k in eta_group:
        factor = z - eta_k
        derivative = derivative * factor + value
        value = value * factor

    return value, derivative


def pairing_matrix(z, eta, pairing=((0, 1), (2, 3))):
    """Build the antisymmetric pairing matrix for one four-quasihole block."""
    z = np.asarray(z, dtype=complex)
    eta = np.asarray(eta, dtype=complex)

    if z.ndim != 1 or len(z) % 2:
        raise ValueError("The electron coordinates must be a 1D array of even length.")
    if eta.shape != (4,):
        raise ValueError("Exactly four quasihole coordinates are required.")

    q, _ = quasihole_polynomial(z, eta[list(pairing[0])])
    r, _ = quasihole_polynomial(z, eta[list(pairing[1])])

    n = len(z)
    A = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(i + 1, n):
            separation = z[i] - z[j]
            if abs(separation) == 0:
                raise ValueError("Two electron coordinates cannot coincide.")
            A[i, j] = (q[i] * r[j] + q[j] * r[i]) / separation
            A[j, i] = -A[i, j]

    return A


def pfaffian(matrix, tolerance=1e-14):
    """Compute the Pfaffian of a complex antisymmetric matrix by elimination."""
    A = np.array(matrix, dtype=complex, copy=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] % 2:
        raise ValueError("The Pfaffian requires an even-dimensional square matrix.")
    if not np.allclose(A, -A.T, atol=1e-10):
        raise ValueError("The input matrix must be antisymmetric.")

    n = A.shape[0]
    result = 1.0 + 0.0j

    for k in range(0, n - 1, 2):
        pivot_index = k + 1 + np.argmax(np.abs(A[k, k + 1:]))
        if abs(A[k, pivot_index]) < tolerance:
            return 0.0 + 0.0j

        if pivot_index != k + 1:
            A[[k + 1, pivot_index], :] = A[[pivot_index, k + 1], :]
            A[:, [k + 1, pivot_index]] = A[:, [pivot_index, k + 1]]
            result *= -1

        pivot = A[k, k + 1]
        result *= pivot

        for i in range(k + 2, n):
            for j in range(i + 1, n):
                A[i, j] += (
                    A[k + 1, i] * A[k, j] - A[k, i] * A[k + 1, j]
                ) / pivot
                A[j, i] = -A[i, j]

    return result


def wavefunction_and_gradient(z, eta, pairing=((0, 1), (2, 3))):
    """Return one four-quasihole Moore–Read block and its analytic x-y gradient.

    The disk wavefunction is Pf(A) * prod_{i<j}(z_i-z_j)^2 times the
    lowest-Landau-level Gaussian exp(-sum_i |z_i|^2 / 4).
    The returned gradient has shape (number of electrons, 2), with columns
    corresponding to derivatives with respect to x_i and y_i.
    """
    z = np.asarray(z, dtype=complex)
    eta = np.asarray(eta, dtype=complex)
    A = pairing_matrix(z, eta, pairing)
    pf = pfaffian(A)

    jastrow = 1.0 + 0.0j
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            jastrow *= (z[i] - z[j]) ** 2

    gaussian = np.exp(-0.25 * np.sum(np.abs(z) ** 2))
    psi = pf * jastrow * gaussian

    if abs(pf) < 1e-14:
        raise np.linalg.LinAlgError(
            "The pairing matrix is singular; the logarithmic derivative is undefined."
        )

    A_inv = np.linalg.inv(A)
    q, qp = quasihole_polynomial(z, eta[list(pairing[0])])
    r, rp = quasihole_polynomial(z, eta[list(pairing[1])])

    holomorphic_log_derivative = np.zeros(len(z), dtype=complex)
    n = len(z)

    for k in range(n):
        dA = np.zeros_like(A)
        for i in range(n):
            for j in range(i + 1, n):
                separation = z[i] - z[j]
                numerator = q[i] * r[j] + q[j] * r[i]

                if k == i:
                    dnumerator = qp[i] * r[j] + q[j] * rp[i]
                    derivative = (dnumerator * separation - numerator) / separation**2
                elif k == j:
                    dnumerator = q[i] * rp[j] + qp[j] * r[i]
                    derivative = (dnumerator * separation + numerator) / separation**2
                else:
                    continue

                dA[i, j] = derivative
                dA[j, i] = -derivative

        pf_log_derivative = 0.5 * np.trace(A_inv @ dA)
        jastrow_log_derivative = 2.0 * sum(
            1.0 / (z[k] - z[j]) for j in range(n) if j != k
        )
        holomorphic_log_derivative[k] = pf_log_derivative + jastrow_log_derivative

    x = z.real
    y = z.imag
    dpsi_dx = psi * (holomorphic_log_derivative - 0.5 * x)
    dpsi_dy = psi * (1j * holomorphic_log_derivative - 0.5 * y)
    gradient = np.column_stack((dpsi_dx, dpsi_dy))

    return psi, gradient
