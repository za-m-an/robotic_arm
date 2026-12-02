# Running the 3D Physics Demo in The Construct

This folder contains a standalone 3D physics script ([run_3d_physics_demo.py](run_3d_physics_demo.py)) designed for **The Construct** (`https://www.theconstructsim.com`) so you can watch a real 3D KUKA robotic arm move, miss on Attempt 1, measure the error with its hand-mounted LiDAR ray, learn online, and succeed on Attempt 2+.

## Step-by-Step Setup in The Construct

1. **Create or Open a ROSject**
   - Log in to [The Construct](https://www.theconstructsim.com).
   - Create a new ROSject (any Ubuntu / Python / ROS2 template works; no ROS packages are required for the PyBullet 3D demo).
   - Click **Run** to open the workspace.

2. **Clone Your Repository**
   Open a **Terminal** inside The Construct and run:
   ```bash
   git clone https://github.com/za-m-an/robotic_arm.git
   cd robotic_arm
   ```

3. **Create a Virtual Environment & Install Dependencies (including PyBullet)**
   *(The Construct's system Python is read-only, so use a local `.venv`.)*
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install --upgrade pip
   python3 -m pip install -e . pybullet
   ```

4. **Run the 3D Physics Demo**
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5
   ```
   - Click the **Graphical Tools** icon (screen/monitor icon) in The Construct toolbar.
   - You will see the **3D PyBullet window** with the KUKA robotic arm, the target cube, and the orange LiDAR measurement ray:
     - **Attempt 1**: The arm moves with zero correction and visibly misses due to the injected calibration offset + scale error.
     - **LiDAR Re-measure**: The orange ray measures how far off the gripper landed.
     - **Attempt 2+**: `HybridCorrector` applies the learned correction and the arm moves directly onto the target cube.

5. **Headless Mode (Terminal Only)**
   If you want to test without opening Graphical Tools:
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5 --headless
   ```
