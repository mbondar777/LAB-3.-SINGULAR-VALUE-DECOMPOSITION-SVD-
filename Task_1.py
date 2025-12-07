import numpy as np

def svd_implementation(A):
    AT_A = A.T @ A
    eigenvalues, V = np.linalg.eigh(AT_A)

    sorted_idx = np.argsort(eigenvalues)[::-1]
    sigma = np.sqrt(np.abs(eigenvalues[sorted_idx]))
    V = V[:, sorted_idx]

    non_zero = sigma > 0
    sigma_pos = sigma[non_zero]
    V_pos = V[:, non_zero]

    U = (A @ V_pos) / sigma_pos
    S = np.diag(sigma_pos)
    VT = V_pos.T

    return U, S, VT

A = np.array([[1,2,3], [4,5,6]])
U, S, VT = svd_implementation(A)

print("U:", U)
print("\nS:", S)
print("\nV^T:", VT)

print("\nDoes it match the original?")
print(np.allclose(A, U @ S @ VT))