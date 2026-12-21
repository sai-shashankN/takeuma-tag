# Environment for the GPU runs (source this): walker modules on the path, NVIDIA EGL for GIF rendering.
export OMP_NUM_THREADS=1
export PYTHONPATH=/home/boop/Specializations/RAS/TakeumaTag/rig:/home/boop/Specializations/RAS/TakeumaTag/rig/walking/v4:/home/boop/Specializations/RAS/TakeumaTag/rig/walking/rl-clock
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking
