import numpy as np
from scipy.optimize import approx_fprime


def gradient_descent(f, x_0, alpha_0=1, apx_LS=False, N=50):
    x = [x_0]
    val = [f(x_0)]

    for i in range(N):
        d = -approx_fprime(x[-1], f)

        if apx_LS:
            alpha = apx_line_search(f, x[-1], d, alpha_0=alpha_0)
        else:
            alpha = alpha_0
        # Update x
        x_new = x[-1] + alpha * d
        x.append(x_new)
        val.append(f(x_new))


    print('Gradient descent method performed ' + str(i+1) + ' iterations')
    return x, val

def apx_line_search(f, x, d, c = 0.1, t = 0.9, alpha_0 = 1):

    alpha= alpha_0
    f_x = f(x)
    
    def phi(a):
        return f(x+ a*d)
    
    phi_prime = approx_fprime(0, phi)
    
    while  phi(alpha) > phi(0) + c * alpha * phi_prime:
        alpha *= t
        
    return alpha

# Function to nicely display the results of our algorithm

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


if __name__ == "__main__":
    f = lambda x: (x[0] - 1) ** 2 + (x[1] - 2) ** 2
    x_0 = np.array([0.0, 0.0])
    g = gradient_descent(f, x_0, alpha_0=1, apx_LS=True, N=10)
    display_results(g[0], g[1])