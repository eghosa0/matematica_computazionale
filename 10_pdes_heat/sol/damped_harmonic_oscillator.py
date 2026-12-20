import numpy as np
import matplotlib.pyplot as plt


m = 1
k = 2
c = 3e-1

x_0 = 4

# Exact solution

A = 2*np.sqrt(m*k)*x_0/np.sqrt(4*m*k-c**2)
delta = np.arccos(np.sqrt(4*m*k-c**2)/(2*np.sqrt(m*k)))

x_true = lambda t: A*np.exp(-c*t/(2*m))*np.cos(np.sqrt(4*m*k-c**2)/(2*m)*t+delta)
t_eval = np.linspace(0,20,1000) # 100

time_step = t_eval[1] - t_eval[0]


plt.figure()

plt.plot(t_eval,x_true(t_eval),'-')
plt.grid()
plt.title('True solution')
plt.show()

# Numerical solution - forward euler

x_approx_f = np.zeros(t_eval.shape)
v_approx_f = np.zeros(t_eval.shape)

x_approx_f[0] = x_0
v_approx_f[0] = 0

for i in range(0,len(t_eval)-1):
    
    v_approx_f[i+1] = (1-time_step*c/m)*v_approx_f[i] - time_step*k/m*x_approx_f[i]
    x_approx_f[i+1] = time_step*v_approx_f[i] + x_approx_f[i]


plt.figure()

plt.plot(t_eval,x_approx_f,'-')
plt.grid()
plt.title('Forward Euler solution')
plt.show()

# Numerical solution - backward euler

x_approx_b = np.zeros(t_eval.shape)
v_approx_b = np.zeros(t_eval.shape)

x_approx_b[0] = x_0
v_approx_b[0] = 0

M = np.array([[1,-time_step],[time_step*k/m, time_step*c/m+1]])

for i in range(0,len(t_eval)-1):
    
    current_state = np.array([[x_approx_b[i]],[v_approx_b[i]]])
    
    new_state = np.linalg.solve(M,current_state)
    
    v_approx_b[i+1] = new_state[1]
    x_approx_b[i+1] = new_state[0]


plt.figure()

plt.plot(t_eval,x_approx_b,'-')
plt.grid()
plt.title('Backward Euler solution')
plt.show()

print('Error with Forward Euler:', np.linalg.norm(x_true(t_eval)-x_approx_f,np.inf))
print('Error with Backward Euler:', np.linalg.norm(x_true(t_eval)-x_approx_b,np.inf))


plt.figure()
plt.plot(t_eval,x_true(t_eval),'-')
plt.plot(t_eval,x_approx_f,'-')
plt.plot(t_eval,x_approx_b,'-')
plt.grid()
plt.legend(['True','Forward Euler','Backward Euler'])
plt.title('Euler and true solution')
plt.show()




