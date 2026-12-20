import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# Calculate X_approx

fig, ax = plt.subplots()

line, = ax.plot(x_eval, X_approx[:,0])


def animate(i):
    line.set_ydata(X_approx[:,i])  # update the data.
    return line,


ani = animation.FuncAnimation(fig, animate, frames=np.arange(len(t_eval)), interval=20, blit=True)

# ani.save("heat_movie.mp4")
ani.save("heat_movie.gif", writer="pillow", fps=20)


