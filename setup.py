#!/usr/bin/env python3
"""
Setup script for Neural Network Visualizer
This script sets up the virtual environment and installs all dependencies
"""

import subprocess
import sys
import os
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(command, check=True, shell=True, 
                              capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        print(e.stderr)
        return False

def main():
    print("Neural Network Visualizer - Setup Script")
    print("="*60)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.system()}")
    
    # Determine the OS
    is_windows = platform.system() == "Windows"
    
    # Step 1: Create virtual environment
    if not os.path.exists("venv"):
        if not run_command(
            f"{sys.executable} -m venv venv",
            "Creating virtual environment..."
        ):
            print("\nFailed to create virtual environment")
            sys.exit(1)
    else:
        print("\nVirtual environment already exists, skipping creation...")
    
    # Step 2: Determine pip path
    if is_windows:
        pip_path = os.path.join("venv", "Scripts", "pip")
        python_path = os.path.join("venv", "Scripts", "python")
    else:
        pip_path = os.path.join("venv", "bin", "pip")
        python_path = os.path.join("venv", "bin", "python")
    
    # Step 3: Upgrade pip
    if not run_command(
        f"{python_path} -m pip install --upgrade pip",
        "Upgrading pip..."
    ):
        print("\nWarning: Failed to upgrade pip, continuing anyway...")
    
    # Step 4: Install requirements
    if not run_command(
        f"{pip_path} install -r requirements.txt",
        "Installing dependencies from requirements.txt..."
    ):
        print("\nFailed to install dependencies")
        print("\nTroubleshooting:")
        print("1. Make sure requirements.txt exists in the current directory")
        print("2. Try running manually:")
        if is_windows:
            print("   venv\\Scripts\\activate")
        else:
            print("   source venv/bin/activate")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    # Step 5: Verify installation
    print("\n" + "="*60)
    print("Verifying installation...")
    print("="*60)
    
    verification_script = """
import sys
try:
    import numpy
    print(f"[OK] NumPy {numpy.__version__}")
except ImportError as e:
    print(f"[FAIL] NumPy: {e}")
    sys.exit(1)

try:
    import tensorflow as tf
    print(f"[OK] TensorFlow {tf.__version__}")
except ImportError as e:
    print(f"[FAIL] TensorFlow: {e}")
    sys.exit(1)

try:
    import matplotlib
    print(f"[OK] Matplotlib {matplotlib.__version__}")
except ImportError as e:
    print(f"[FAIL] Matplotlib: {e}")
    sys.exit(1)

try:
    import pygame
    print(f"[OK] Pygame {pygame.__version__}")
except ImportError as e:
    print(f"[FAIL] Pygame: {e}")
    sys.exit(1)

try:
    import PIL
    print(f"[OK] Pillow {PIL.__version__}")
except ImportError as e:
    print(f"[FAIL] Pillow: {e}")
    sys.exit(1)

print("\\n[SUCCESS] All dependencies installed successfully!")
"""
    
    result = subprocess.run(
        [python_path, "-c", verification_script],
        capture_output=True,
        text=True
    )
    
    print(result.stdout)
    
    if result.returncode != 0:
        print(result.stderr)
        print("\nSome dependencies failed to install correctly")
        sys.exit(1)
    
    # Success!
    print("\n" + "="*60)
    print("Setup completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Activate the virtual environment:")
    if is_windows:
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    print("\n2. Train the model:")
    print("   python train_model.py")
    print("\n3. Run the visualizer:")
    print("   python visualizer.py")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()