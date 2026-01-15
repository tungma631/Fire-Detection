import sys
import platform
import subprocess

print(f"Python Version: {sys.version}")
print(f"Platform: {platform.platform()}")

try:
    print("\n--- Nvidia-smi ---")
    subprocess.run(["nvidia-smi"], check=True)
except Exception as e:
    print(f"nvidia-smi failed: {e}")

try:
    print("\n--- Pip config ---")
    subprocess.run(["pip", "--version"], check=True)
except:
    pass
