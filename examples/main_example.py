# examples/main_example.py
import fastgi as fgi
import matplotlib.pyplot as plt
import numpy as np

def main():
    # --- 1. Load a point cloud ---
    # The config automatically tries to find common property names for position and color.
    try:
        ply_file = fgi.PlyFile(path='points.ply')
    except (IOError, ValueError) as e:
        print(f"Error loading PLY file: {e}")
        # Create a dummy point cloud if file not found
        print("Creating a dummy point cloud for demonstration.")
        dummy_points = np.random.rand(10000, 3) * 10
        dummy_colors = np.random.rand(10000, 3)
        ply_file.points = dummy_points
        ply_file.colors = dummy_colors
        
    # --- Optional: Visualize the input point cloud ---
    # fgi.view_ply('points.ply')
    
    # --- 2. Fit Gaussians ---
    # You can customize the fitting process with a config.
    fit_config = fgi.FitConfig(
        max_points_in_cluster=32,
        color_homogeneity_threshold=0.15,
        use_gmm=True
    )
    gaussians = fgi.Fit(ply_file, config=fit_config)
    
    # --- 3. Save the Gaussians ---
    # This saves the result in a standard PLY format for 3DGS viewers.
    gaussians.save("gs_test.ply")
    
    # --- 4. Render a test image ---
    # You can specify camera settings and other rendering options.
    render_config = fgi.RenderConfig(
        resolution=(800, 600),
        fov_degrees=70,
        view_at_center=True # Automatically frame the object
    )
    
    print("Rendering test image...")
    image = gaussians.test_render(config=render_config)
    
    # --- 5. Display the image ---
    plt.imshow(image)
    plt.title("FastGI Test Render")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()