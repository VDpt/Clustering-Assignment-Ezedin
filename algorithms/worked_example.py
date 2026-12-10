"""Small hand-calculated example of centroid update and nearest-center assignment."""
import numpy as np
points=np.array([[2.,3.],[3.,3.],[3.,4.]])
centroid=points.mean(axis=0)
new_point=np.array([3.,3.5]); distance=np.linalg.norm(new_point-centroid)
print("Points:\n",points); print("Coordinate-wise centroid:",centroid); print("Distance of new point",new_point,"to centroid:",round(distance,3))
