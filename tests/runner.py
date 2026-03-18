import subprocess
import sys

def run_tests():
    try:
        print("Running tests...")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_respiratory_analyzer.py", "-v"],
            capture_output=True,
            text=True,
            timeout=15
        )
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
    except subprocess.TimeoutExpired as e:
        print("TIMEOUT:")
        if e.stdout:
            print(e.stdout.decode('utf-8'))
        if e.stderr:
            print(e.stderr.decode('utf-8'))

    try:
        print("Running verify...")
        result2 = subprocess.run(
            [sys.executable, "tests/verify_respiratory_analysis.py"],
            capture_output=True,
            text=True,
            timeout=15    
        )
        print("STDOUT2:")
        print(result2.stdout)
        print("STDERR2:")
        print(result2.stderr)
    except subprocess.TimeoutExpired as e:
        print("TIMEOUT 2")

if __name__ == "__main__":
    run_tests()
