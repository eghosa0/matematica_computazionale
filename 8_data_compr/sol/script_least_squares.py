import numpy as np
from scipy.linalg import solve, qr
import matplotlib.pyplot as plt

n = 10
d = 2

f = lambda x: np.sin(2*x) - x**2

x = np.linspace(-5,5,n)
xx = np.linspace(-5,5,1000)
    
coeffs = np.polyfit(x, f(x), d)

yy = np.polyval(coeffs, xx)

plt.figure()

plt.plot(xx,f(xx),'-k')
plt.plot(xx,yy,'-r')
plt.plot(x,f(x),'ob')
plt.title('Least-squares approximation')
plt.legend(['Function','Reconstruction'])
plt.show()


## Normal equations

A = np.zeros((n,d+1))

for i in range(0,d+1):
    
    A[:,i] = x**(d-i)

b = f(x).reshape(-1,1) # Function evaluation reshaped to be a column vector
    
coeffs_normal = solve(A.T@A,A.T@b)

## QR factorization

Q,R = qr(A)

b_tilde = (Q.T@b)[:d+1]
R_tilde = R[:d+1,:d+1]

coeffs_qr = solve(R_tilde,b_tilde)
