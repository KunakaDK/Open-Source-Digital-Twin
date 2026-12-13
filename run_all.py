"""Reproduce every result in the README, in order."""
import subprocess, sys, pathlib
SRC = pathlib.Path(__file__).parent / "src"
for step in ["pipeline.py", "assimilate.py", "surrogate.py", "real_data.py", "figures.py", "figures_real.py"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(SRC / step)], check=True, cwd=pathlib.Path(__file__).parent)
print("\nDone. Launch the dashboard with:  streamlit run src/dashboard.py")
