import numpy as np
from scipy.linalg import solve

def jacobi(A,b,x,tol=1e-10,max_it=1000):

    """
    ----------- Inputs ---------
    A   : the matrix
    b : the right-hand term
    x : initial guess
    tol : tolerance 
    max_it: maximum number of iterations
    ------------ Outputs ---------
    x   : the solution found
    errs: all the relative errors computed between subsequent iterations
    iters: number of iterations
    ----------------------------------
    """
    
    M = np.diag(np.diag(A))
    
    if np.linalg.det(M) == 0:
        
       raise ValueError('Method not applicable')
    
    errs = []
    N = M - A
         
    for iters in range(0,max_it):
        
        x_old = x.copy()
        x = solve(M,(N@x_old) + b)
        
        errs.append(np.linalg.norm(x-x_old,2)/np.linalg.norm(x,2))
        
        if errs[-1] < tol:
            
            return x, np.array(errs), iters
        
    
    return x, np.array(errs), iters


