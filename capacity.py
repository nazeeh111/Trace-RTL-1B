import numpy as np,time
a=np.ones((2048,2048),'f')
b=a@a
for i in range(5):
 t=time.monotonic()
 b=a@a
 print(2*2048**3/(time.monotonic()-t)/1e9)
