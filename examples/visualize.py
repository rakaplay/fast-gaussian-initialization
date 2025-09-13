# examples/vizualize.py
import fastgi as fgi
import numpy as np
import matplotlib.pyplot as plt

def main():
    # --- 1. Load or create a point cloud ---
    try:
        ply_file = fgi.PlyFile(path="points.ply")
    except (IOError, ValueError):
        print("PLY file not found. Creating a dummy point cloud.")
        points = np.random.rand(1000, 3) * 10  # 1000 points in a 10x10x10 cube
        colors = np.random.rand(1000, 3)       # RGB colors [0,1]
        ply_file = fgi.PlyFile()
        ply_file.points = points
        ply_file.colors = colors

    # visualize the point cloud 
    fgi.view_ply("points.ply", window_size=(400, 400))

if __name__ == "__main__":
    main()
