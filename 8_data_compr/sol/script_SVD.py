import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

k = 5

I = np.asarray(Image.open('Lenna.png'))

U, s, V = np.linalg.svd(I)

plt.figure()

plt.semilogy(s,'-')
plt.title('Singular values of I')
plt.show()

## First compression

s_k = s.copy()
s_k[k:] = 0
I_comp = (U@np.diag(s_k)@V).astype(np.uint8)
I_comp = Image.fromarray(I_comp)
I_comp.save('Lenna_compressed.png')

## Second compression

s_k = s.copy()
s_k[:k] = 0
I_comp = (U@np.diag(s_k)@V).astype(np.uint8)
I_comp = Image.fromarray(I_comp)
I_comp.save('Lenna_compressed_bis.png')

