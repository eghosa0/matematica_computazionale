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
        x = solve(M,N@x_old + b)
        
        errs.append(np.linalg.norm(x-x_old,2)/np.linalg.norm(x,2))
        
        if errs[-1] < tol:
            
            return x, np.array(errs), iters
        
    
    return x, np.array(errs), iters


def sor(A,b,x,w,tol=1e-10,max_it=1000):

    """
    ----------- Inputs ---------
    A   : the matrix
    b : the right-hand term
    x : initial guess
    w : relaxation parameter
    tol : tolerance 
    max_it: maximum number of iterations
    ------------ Outputs ---------
    x   : the solution found
    errs: all the relative errors computed between subsequent iterations
    iters: number of iterations
    ----------------------------------
    """

    if w < 0 or w > 2:
        
       raise ValueError('Method not applicable')
       
    D = np.diag(np.diag(A))
    
    if np.linalg.det(D) == 0:
        
       raise ValueError('Method not applicable')
       
    B = -np.tril(A,-1)
    C = -np.triu(A,1)
    
    M = D - w*B
    N = (1-w)*D+w*C
    
    errs = []
         
    for iters in range(0,max_it):
        
        x_old = x.copy()
        x = solve(M,N@x_old + w*b)
        
        errs.append(np.linalg.norm(x-x_old,2)/np.linalg.norm(x,2))
        
        if errs[-1] < tol:
            
            return x, np.array(errs), iters
        
    
    return x, np.array(errs), iters
