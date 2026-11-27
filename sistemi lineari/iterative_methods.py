import numpy as np


A = np.array([[4, -1, 1],
              [-1, 4, -2],
              [1, -2, 4]])

b = np.array([5, 1, 9])


def standard():
    x = np.linalg.inv(A)@b
    x = np.linalg.solve(A, b)
    return x


def Jacobi(x_0 = np.array([1, 1, 1]), max_iter=100, tol=1e-6):
    D = np.diag(np.diag(A))
    N = -(A-D)
    L = -np.tril(N)
    U = -np.triu(N)
    X = [x_0]

    for i in range(max_iter):
        x_new = np.array([])
        for i in range(len(x_0)):
            x_i = (b[i] + -(L+U)[i]@X[-1])/D[i, i]
            x_new = np.append(x_new, x_i)
        if np.max(np.abs(x_new - X[-2])) < tol:  
            return X
    raise RuntimeError(f"Gauss-Seidel non converge in {max_iter} iterazioni")


def gauss_seidel(x_0 = np.array([1, 1, 1]), max_iter=100, tol=1e-6):
    D = np.diag(np.diag(A))
    N = -(A-D)
    L = -np.tril(N)
    U = -np.triu(N)
    X = [x_0]

    for i in range(max_iter):
        x_new = np.array([])
        for i in range(len(x_0)):
            x_i = (b[i] - L[i, :i]@x_new - U[i, i:]@X[-1][i:])/D[i, i]
            x_new = np.append(x_new, x_i)
        
        X.append(x_new)
        if np.max(np.abs(x_new - X[-2])) < tol:
            return X
    raise RuntimeError(f"Gauss-Seidel non converge in {max_iter} iterazioni")


def SOR(x_0 = np.array([1, 1, 1]), w = 1, max_iter=100, tol=1e-6):
    D = np.diag(np.diag(A))
    N = -(A-D)
    L = -np.tril(N)
    U = -np.triu(N)
    X = [x_0]

    for i in range(max_iter):
        x_new = np.array([])
        for i in range(len(x_0)):
            x_i = (1-w)*X[-1][i] + (w/D[i, i])*(b[i] - L[i, :i]@x_new - U[i, i:]@X[-1][i:])
            x_new = np.append(x_new, x_i)
        
        X.append(x_new)
        if np.max(np.abs(x_new - X[-2])) < tol:
            return X
    raise RuntimeError(f"SOR non converge in {max_iter} iterazioni")


print(SOR())