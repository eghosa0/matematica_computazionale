import numpy as np


def interior_point_method(A, b, c, x_0, y_0, s_0, max_iter=500, print_all = True, print_every_X_iter = 50, centering_factor = 0.5, eps = 1e-5):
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
        r_c = A.T @ y + s - c
        r_xs = np.diag(x) @ np.diag(s) @ np.ones(n) - centering_factor*mu*np.ones(n)

        # Compute the Jacobian matrix as a block matrix
        Jacobian = np.block([[A, np.zeros((m, m)), np.zeros((m, n))],
                      [np.zeros((n, n)), A.T, np.eye(n)],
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




###############
#Simplified LP (spend all the budget)
###############

# Define the LP in standard form:
c = np.array([-0.08, -0.05, -0.1, 0, 0,0], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1,0,0,0], [0, 1, 0, -1, 0,0],
              [-1, 0, 1, 0, 1, 0],[1, 0, 0, 0, 0, -1]  ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 200,0,300])  # Right-hand side of the constraints

print_lp_standard_form(A, b, c)


x_0 = np.ones(6)
y_0 = np.zeros(4)
s_0 = np.ones(6)


print('\n\nLP from task 5\n')

# Objective function coefficients
c = np.array([-10.3, -10.1, -11.8, -11.4, -12.7, -12.2, -9.5, -9.9, -3.6, -4.2])

# Coefficient matrix for constraints
A = np.array([
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, -1, 0.4],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1 ,1]
])


# Right-hand side vector
b = np.array([150000, 150000, 100000, 100000, 125000, 0, 250000, 200000, 500000])


#   Concatenate A with the identity matrix to add slack variables (turns inequalities into equalities)    
A = np.concatenate((A, np.eye(9)), axis = 1)

#   CORRECTIONS: modify the sign of slack variables relative to ''at least'' constraints
A[3, 13] = -1
A[4, 14] = -1

c = np.concatenate((c, np.zeros(9))) # the objective function vector must have the same dimension as the number of variables

print_lp_standard_form(A, b, c)

m, n = A.shape
x_0 = np.ones(n)
y_0 = np.zeros(m)
s_0 = np.ones(n)



print('\nInterior Point Method:')

x, y, s, opt,mu, num_iterations = interior_point_method(A, b, c, x_0, y_0, s_0, print_every_X_iter=50)


print("\n\nOptimal Solution: ", x)
print("Optimal Value: ", opt)
print("Last value of mu: ", mu) 
print("Number of Iterations: ", num_iterations) 


print("\n\nTask 6: \n By looking at the optimal dual variables we can guess which constraint can be slightly modified in order to increase the objective value: ", y)

print("The fith component of y is y[4]= 6.27, meaning that we can slightly decrease the right-hand side of the corresponding constraint and expect a better objective value:")

b[4] -= 5000

 
x, y, s, opt,mu, num_iterations = interior_point_method(A, b, c, x_0, y_0, s_0, print_every_X_iter=50)


print("\n\nOptimal Solution: ", x)
print("Optimal Value: ", opt)
print("Last value of mu: ", mu) 
print("Number of Iterations: ", num_iterations) 






#########
#   LP 1  

#this LP has a redundant constraint (second constraint = first + third), which can cause the Jacobian to become singular!
#########

c = np.array([-0.05, -0.07, -0.1], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1], [2, 3, 4],
              [1,2,3] ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 2500,1500])  # Right-hand side of the constraints

print('\nSolution for LP 1: we remove one constraint (say the third) so that the coefficient matrix has full rank and the Jacobian will not be singular')
A = np.array([[1, 1, 1], [2, 3, 4],
              ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 2500])  # Right-hand side of the constraints


print_lp_standard_form(A, b, c)


x_0 = np.ones(3)
y_0 = np.zeros(2)
s_0 = np.ones(3)

print('\nInterior Point Method:')

x, y, s, opt,mu, num_iterations = interior_point_method(A, b, c, x_0, y_0, s_0)


print("\n\nOptimal Solution: ", x)
print("Optimal Value: ", opt)
print("Last value of mu: ", mu) 
print("Number of Iterations: ", num_iterations) 
#########
#   LP 2
# This LP is infeasible because the second constraint with RHS 500 contradicts the first (with non-negative variables)
#########


# Define the LP in standard form:
c = np.array([-0.05, -0.07, -0.1], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1], [2, 3, 4] ], dtype = float)  # Coefficients of the constraints
b = np.array([1000, 500])  # Right-hand side of the constraints

print('\nSolution for LP 2: we turn the second constraint into an ''at least'' constraint by adding a slack variable')

# Define the LP in standard form:
c = np.array([-0.05, -0.07, -0.1, 0], dtype = float)  # Coefficients of the objective function
A = np.array([[1, 1, 1, 0], [2, 3, 4, -1] ], dtype = float) 

print_lp_standard_form(A, b, c)


x_0 = np.ones(4)
y_0 = np.zeros(2)
s_0 = np.ones(4)

print('\nInterior Point Method:')

x, y, s, opt,mu, num_iterations = interior_point_method(A, b, c, x_0, y_0, s_0)

print("\n\nOptimal Solution: ", x)
print("Optimal Value: ", opt)
print("Last value of mu: ", mu) 
print("Number of Iterations: ", num_iterations) 

