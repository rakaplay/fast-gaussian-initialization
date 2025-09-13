# examples/fast_example.py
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

    # --- Optional: visualize the point cloud ---
    fgi.view_ply("points.ply", window_size=(400, 400))

    # --- 2. Fit Gaussians with deviation 0.03 and max 500 points per cluster ---
    fit_config = fgi.FitConfig(
        max_points_in_cluster=500,
        color_homogeneity_threshold=0.1,
        use_gmm=False
    )
    gaussians = fgi.Fit(ply_file, config=fit_config)

    # --- 3. Save Gaussians to PLY ---
    gaussians.save("gs_example.ply")

    # --- 4. Render the result ---
    render_config = fgi.RenderConfig(
        resolution=(800, 600),
        fov_degrees=70,
        view_at_center=True
    )
    image = gaussians.test_render(config=render_config)

    # --- 5. Display the rendered image ---
    plt.imshow(image)
    plt.title("FastGI Mini Example Render")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
