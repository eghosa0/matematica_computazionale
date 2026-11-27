import numpy as np



def interior_point_method(A, b, c, x_0, y_0, s_0, max_iter=500, print_all = True, print_every_X_iter = 10, centering_factor = 0.5, eps = 1e-5):
    m, n = A.shape

    # Initialize our variables 
    x, y, s = x_0.copy(), y_0.copy(), s_0.copy() # copy function ensures that the original variables x_0, y_0, s_0 are not modified

    for iteration in range(max_iter):
        
        # Compute mu
        mu = s @ x / n
        
        # Stopping criterion
        if mu < eps:
            break
        
        # Compute residuals: the first and the second represent primal and dual infeasibility, and the third complementary slackness
        r_b = A @ x - b
        r_c = ###########
        r_xs = np.diag(x) @ np.diag(s) @ np.ones(n) - centering_factor*mu*np.ones(n)

        # Compute the Jacobian matrix as a block matrix
        Jacobian = np.block([[A, np.zeros((m, m)), np.zeros((m, n))],
                      [np.zeros((n, n)), ######
                       , np.eye(n)],
                      [np.diag(s), np.zeros((n, m)), np.diag(x)]])

        # Calculate the right-hand side and solve for the Newton step
        rhs = np.concatenate((-r_b, -r_c, -r_xs))
        delta = np.linalg.solve(Jacobian, rhs)
        
        # We scale delta so that variables x,s stay strictly positive, based on the following parameter.
        step_parameter = 0.9
        
        # We can safely ignore indices for which delta is non-negative, as those won't bring x toward 0
        
        range_x = [i for i in range(n) if delta[i] <0]
        range_delta = [i for i in range(n) if delta[n+m+i] <0]
        if range_x+range_delta:
            alpha_max = min([-x[i]/delta[i] for i in range_x]+[-s[i]/delta[n+m+i] for i in range_delta] ) #alpha_max is the largest value so that x+alpha*delta and s + alpha*delta are non-negative
            alpha = min(1, step_parameter*alpha_max) # We set alpha so that no component of x + alpha*delta is too close to 0, and no bigger than 1 in any case
        else:
            alpha= 1 #in this case delta is non-negative, hence we can do a full step

        # Update primal variables
        x += alpha * delta[:n]
        
        # Update dual variables
        y += alpha * delta[n: n+m]
        s += alpha * delta[n+m: 2*n+m]


        if print_all and  iteration % print_every_X_iter == 1:
            print('\nIteration '+str(iteration)+': ')
            print("Current Solution (x):", x)
            print("Current Dual Solution (y):", y)
            print("Current Slack Variables (s):", s)
            print('Current mu: '+str(mu))
            print('\n')

    opt = c @ x 
    return x, y, s, opt,mu, iteration


# Extra code that can be useful to visualize the LP you wrote 
def print_lp_standard_form(A, b, c):
    m, n = A.shape

    # Print the objective function
    print("Minimize:")
    print("  ", end="")
    if c[0] != 0:
        print(f" {c[0]}x_{1}", end="")
    for j in range(1, n):
        if c[j]>0:
            print(f" + {c[j]}x_{j + 1}", end="")
        elif c[j]<0:
            print(f" {c[j]}x_{j + 1}", end="")
    print("\nSubject to:")

    # Print the constraints
    for i in range(m):
        print("  ", end="")
        for j in range(n):
            if A[i,j] > 0:
                if A[i,j] == 1:
                    print(f" + x_{j + 1}", end="")
                elif A[i,j]  == int(A[i,j]):
                    print(f" + {int(A[i,j] )}x_{j + 1}", end="")
                else:
                    print(f" + {A[i, j]}x_{j + 1}", end="")
            elif A[i, j] < 0:
                if A[i,j] == -1:
                    print(f" - x_{j + 1}", end="")
                elif A[i,j]  == int(A[i,j]):
                    print(f" {int(A[i,j] )}x_{j + 1}", end="")
                else:
                    print(f" - {abs(A[i, j])}x_{j + 1}", end="")
        print(f" = {b[i]}")

    # Print non-negativity constraints
    print("  ", end="")
    for j in range(n):
        print(f" x_{j + 1} >= 0, ", end="")

    print("\n")



print('\n\nLP from task 4\n')


# Define the LP in standard form:
c = np.array([-0.08, -0.05, -0.1, 0, 0, 0,0], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1, 1, 0,0,0], [0, 1, 0, 0, -1, 0,0],
              [-1, 0, 1, 0, 0, 1, 0],[1, 0, 0, 0, 0, 0, -1]  ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 200, 0, 300])  # Right-hand side of the constraints

print_lp_standard_form(A, b, c)


x_0 = np.ones(7)
y_0 = np.zeros(4)
s_0 = np.ones(7)

np.set_printoptions(precision= 2, suppress=True)

print('\nInterior Point Method:')

x, y, s, opt,mu, num_iterations = interior_point_method(A, b, c, x_0, y_0, s_0)


print("\n\nOptimal Solution: ", x)
print("Optimal Value: ", opt)
print("Last value of mu: ", mu) 
print("Number of Iterations: ", num_iterations) 


########
#
# Task 7
#
#   LP 1
#
########

c = np.array([-0.05, -0.07, -0.1], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1], [2, 3, 4],
              [1,2,3] ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 2500,1500])  # Right-hand side of the constraints

#print_lp_standard_form(A, b, c)


x_0 = np.ones(3)
y_0 = np.zeros(3)
s_0 = np.ones(3)


#########
#   LP 2
#########


# Define the LP in standard form:
c = np.array([-0.05, -0.07, -0.1], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1], [2, 3, 4] ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 500])  # Right-hand side of the constraints

#print_lp_standard_form(A, b, c)


x_0 = np.ones(3)
y_0 = np.zeros(2)
s_0 = np.ones(3)
