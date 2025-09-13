# Fast Gaussian Initialization (FGI)

**Fast Gaussian Initialization (FGI)** is a new fast method for converting a dense colored 3D point cloud into a compact and visually compelling representation using 3D Gaussian splats. 

Unlike traditional 3D Gaussian Splatting (3DGS) which relies on lengthy neural network optimization, FGI achieves blockout-like quality results by clustering point clouds and fitting Gaussian Mixture Models (GMMs) or PCA approximations to these clusters in a single, rapid post-processing step.

This method is designed to provide a highly compressed and visually appealing (considering the speed) 3D representation, ideal for fast converting, compact storage, and efficient transmission, particularly on resource-constrained devices or in scenarios requiring quick 3DGS reconstruction.
