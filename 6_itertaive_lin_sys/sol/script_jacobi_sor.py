import numpy as np
from scipy.linalg import eig
import matplotlib.pyplot as plt
from iterative_solvers import jacobi, sor

n = 50

A = np.zeros((n,n))

for i in range(0,n):
    
    for j in range(0,n):
        
        if j == i:
            
            A[i,j] = i + 2
            
        elif j == i+1:
            
            A[i,j] = (-1)**i
            
        elif j == i-1:
            
            A[i,j] = (-1)**(i+1)

omega_vec = np.linspace(0,2,102)[1:-1]

radii = []
radius_opt = 10000

for w in omega_vec:
    
    D = np.diag(np.diag(A))
    B = -np.tril(A,-1)
    C = -np.triu(A,1)
    M = D - w*B
    N = (1-w)*D+w*C
    P = np.linalg.inv(M)@N
    
    radius = np.max(np.abs(eig(P)[0]))
    
    if radius < radius_opt:
        
        radius_opt = radius.copy()
        w_opt = w
        
    radii.append(radius)
    
plt.figure()
plt.plot(omega_vec,radii,'k-')
plt.title('The spectral radius varying w')
plt.show()

## Comparison of methods

b = 3*np.ones((n,1))

x = 3*b.copy()

x_jac, errs_jac, iters_jac = jacobi(A,b,x)
x_gs, errs_gs, iters_gs = sor(A,b,x,1)
x_sor, errs_sor, iters_sor = sor(A,b,x,w_opt)

print('Number of iterations with the Jacobi method:',iters_jac)
print('Number of iterations with the Gauss-Seidel method:',iters_gs)
print('Number of iterations with the optimized SOR method:',iters_sor)

D = np.diag(np.diag(A))
B = -np.tril(A,-1)
C = -np.triu(A,1)

P_J = np.linalg.inv(D)@(-(B+C))
P_GS = np.linalg.inv(D+B)@(-C)

print('Spectral radius of the iteration matrix in Jacobi method:',np.max(np.abs(eig(P_J)[0])))
print('Spectral radius of the iteration matrix in Gauss-Seidel method:',np.max(np.abs(eig(P_GS)[0])))
print('Spectral radius of the iteration matrix in optimized SOR method:',radius_opt)

