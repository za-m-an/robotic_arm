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

3. **Install Dependencies (including PyBullet)**
   ```bash
   python3 -m pip install --upgrade pip
   python3 -m pip install -e . pybullet
   ```

4. **Run the 3D Physics Demo**
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5
   ```
   - Click the **Graphical Tools** icon in The Construct toolbar to see the live 3D KUKA arm motion window (and it also saves `outputs/construct_3d_motion.gif`).
   - PyBullet runs 3D rigid-body physics in `p.DIRECT` mode so it never hits Docker/VNC `X_ShmPutImage` crashes.

5. **Headless Mode (Terminal Only)**
   If you want to test without opening Graphical Tools:
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5 --headless
   ```

## Running on a MacBook (macOS)

You can either open **The Construct** in Safari/Chrome on your MacBook using the steps above, **or** run the 3D PyBullet physics demo directly on your MacBook locally:

1. **Clone the Repository & Create a Virtual Environment**
   ```bash
   git clone https://github.com/za-m-an/robotic_arm.git
   cd robotic_arm
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install Dependencies (including PyBullet)**
   ```bash
   python3 -m pip install --upgrade pip
   python3 -m pip install -e . pybullet
   ```

3. **Run the 3D Physics Demo**
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5
   ```
   - A live 3D Matplotlib window will open showing the KUKA arm, target cube, and LiDAR ray.
   - The animated recording is also saved to `outputs/construct_3d_motion.gif` (open with `open outputs/construct_3d_motion.gif`).

4. **Headless Mode on MacBook**
   ```bash
   python3 the_construct/run_3d_physics_demo.py --episodes 5 --headless
   open outputs/construct_3d_motion.gif
   ```
