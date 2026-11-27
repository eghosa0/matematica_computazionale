import numpy as np
from scipy.linalg import solve, eigh
from scipy.optimize import approx_fprime

def newton_method(f, x_0, N=100, damping_factor = 0.5, eps=1e-6):
    x = [x_0]
    val = [f(x_0)]

    for i in range(N):
        gradient = approx_fprime(x[-1], f)
        hessian = approx_hessian(x[-1], f)

        if not is_positive_definite(hessian):
            hessian = hessian + damping_factor * np.eye(len(x_0))

        d = solve(hessian, -gradient)
        
        x.append(x[-1] + d)
        val.append(f(x[-1]))

        if np.linalg.norm(d) < eps:
            break

    print('Newton\'s method performed ' + str(i+1) + ' iterations')
    return x, val

def is_positive_definite(matrix, tol = 1e-04):
    
    # Compute the eigenvalues
    eigenvalues = eigh(matrix, eigvals_only = True)
    return np.all(eigenvalues > tol)


# replace this with a function returning the correct Hessian of your f for more accurate results.
def approx_hessian(x, f):
    n = len(x)
    hessian = np.zeros((n, n))

    for i in range(n):
        def grad_i(y):
            return approx_fprime(y, f, epsilon=1e-5)[i]
        hess_i = approx_fprime(x, grad_i, epsilon=1e-5)
        
        for j in range(n):
            if i <= j:
                hessian[i, j] = hess_i[j]

                hessian[j, i] = hess_i[i]
    return hessian

def display_results(x, values, prec=3):
    np.set_printoptions(precision=prec, suppress=True)
    
    header = f"{'Iteration':<12}{'x Values':<40}{'Function Value':<20}"
    separator = "=" * len(header)

    print(header)
    print(separator)

    for i in range(len(x)):
        x_values = ', '.join(f"{val:.{prec}f}" for val in x[i])
        value_str = f"{values[i]:.{prec}f}"

        print(f"{i + 1:<12}{x_values:<40}{value_str:<40}")


def f(x):
    Q = np.diag([100, 10, 1])
    return float(x.T @ Q @ x)


if __name__ == "__main__":
    x_0 = np.array([1.0, 1.0, 1.0])
    g = newton_method(f, x_0, N=10)
    display_results(g[0], g[1])