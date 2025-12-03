#!/usr/bin/env python3
"""
Install all nvidia_rag dependencies for Isaac Sim.

This script installs all required Python packages for the nvidia_rag extension.
Run this script using Isaac Sim's Python interpreter.

Usage:
    <isaac_sim_python_path>\python.exe install_all_dependencies.py
"""

import subprocess
import sys
import os

def find_python_exe():
    """Find the correct Python executable from sys.executable."""
    exe_path = sys.executable
    
    # If it's already python.exe, use it
    if exe_path.lower().endswith("python.exe"):
        return exe_path
    
    # If it's kit.exe, find python.exe in the same directory or python subdirectory
    if exe_path.lower().endswith("kit.exe"):
        kit_dir = os.path.dirname(exe_path)
        
        # Try: <kit_dir>/python/python.exe (most common)
        python_path = os.path.join(kit_dir, "python", "python.exe")
        if os.path.exists(python_path):
            return python_path
        
        # Try: <kit_dir>/python.exe
        python_path = os.path.join(kit_dir, "python.exe")
        if os.path.exists(python_path):
            return python_path
        
        # Try: <kit_dir>/../python.exe (parent directory)
        parent_dir = os.path.dirname(kit_dir)
        python_path = os.path.join(parent_dir, "python.exe")
        if os.path.exists(python_path):
            return python_path
    
    # Fallback: try to find python.exe in common locations
    possible_paths = [
        r"E:\isaacsim\kit\python\python.exe",
        r"E:\isaacsim\python\python.exe",
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    # Last resort: return sys.executable and hope for the best
    return exe_path

def install_dependencies():
    """Install all nvidia_rag dependencies."""
    
    # Find the correct Python executable
    python_exe = find_python_exe()
    
    print("=" * 80)
    print("Installing nvidia_rag Dependencies")
    print("=" * 80)
    print(f"sys.executable: {sys.executable}")
    print(f"Using Python: {python_exe}\n")
    
    # Verify Python executable exists
    if not os.path.exists(python_exe):
        print(f"ERROR: Python executable not found at: {python_exe}")
        print("\nPlease specify the correct Python path manually:")
        print("  python_exe = r'E:\\isaacsim\\kit\\python\\python.exe'")
        return 1
    
    # Complete list of all dependencies
    dependencies = [
        # Core dependencies
        "nv-ingest-client",
        "opentelemetry-api",
        "opentelemetry-sdk",
        
        # LangChain dependencies
        "langchain-text-splitters",
        "langchain-milvus",  # May need pymilvus>=2.3.0
        "langchain-elasticsearch",  # For Elasticsearch VDB
        "langchain-nvidia-ai-endpoints",  # For NVIDIA AI endpoints
        "langchain-openai",  # For VLM/OpenAI models
        "langchain-community",  # For HuggingFace embeddings
        
        # Configuration and utilities
        "dataclass-wizard",
        "lark",  # For metadata validation
        "bleach",  # For HTML sanitization in response validation
        
        # Vector databases
        "pymilvus[bulk_writer]>=2.5.0,<2.6.0",  # For Milvus - need 2.5+ for Function and bulk_writer support
        "pymilvus-model",  # For pymilvus.model (separate package!)
        "elasticsearch",  # For Elasticsearch (optional if using Milvus)
        
        # Object storage
        "minio",
        
        # Web framework (for RAG server)
        "fastapi",
        "uvicorn",  # ASGI server for FastAPI
        "aiohttp",  # Async HTTP client (used in health checks)
        
        # Monitoring
        "prometheus-client",  # For metrics
        
        # Image processing
        "Pillow",  # For PIL (Python Imaging Library)
        
        # Data processing
        "pandas",  # For data manipulation
        "requests",  # HTTP library
        
        # Configuration files
        "pyyaml",  # For YAML config files
    ]
    
    # Track results
    installed = []
    failed = []
    skipped = []
    
    print(f"Installing {len(dependencies)} packages...\n")
    
    # First, ensure pymilvus is upgraded to latest version (needed for pymilvus.model)
    print("Ensuring pymilvus is up-to-date...", end=" ", flush=True)
    try:
        subprocess.run(
            [python_exe, "-m", "pip", "install", "--upgrade", "pymilvus>=2.3.0"],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore'
        )
        print("✓")
    except:
        print("⚠")
    
    print()
    
    for dep in dependencies:
        try:
            print(f"[{len(installed) + len(failed) + len(skipped) + 1}/{len(dependencies)}] Installing {dep}...", end=" ", flush=True)
            
            # Check if already installed
            result = subprocess.run(
                [python_exe, "-m", "pip", "show", dep],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='ignore'  # Ignore encoding errors
            )
            
            if result.returncode == 0:
                print("✓ (already installed)")
                skipped.append(dep)
                continue
            
            # Install the package
            result = subprocess.run(
                [python_exe, "-m", "pip", "install", dep],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='ignore',  # Ignore encoding errors in pip output
                check=True
            )
            
            print("✓")
            installed.append(dep)
            
        except subprocess.CalledProcessError as e:
            # Some packages are optional
            optional_packages = ["elasticsearch", "langchain-elasticsearch", "langchain-openai", "uvicorn", "prometheus-client", "requests"]
            if dep in optional_packages:
                print(f"⚠ (optional - failed but continuing)")
                failed.append((dep, "optional"))
            else:
                print(f"✗ FAILED")
                failed.append((dep, str(e)))
        except Exception as e:
            print(f"✗ ERROR: {e}")
            failed.append((dep, str(e)))
    
    # Print summary
    print("\n" + "=" * 80)
    print("Installation Summary")
    print("=" * 80)
    print(f"✓ Installed: {len(installed)} packages")
    if installed:
        for dep in installed:
            print(f"  - {dep}")
    
    print(f"\n⚠ Skipped (already installed): {len(skipped)} packages")
    if skipped:
        for dep in skipped:
            print(f"  - {dep}")
    
    print(f"\n✗ Failed: {len(failed)} packages")
    if failed:
        for dep, error in failed:
            if isinstance(error, str) and error == "optional":
                print(f"  - {dep} (optional, can continue without it)")
            else:
                print(f"  - {dep}: {error}")
    
    print("\n" + "=" * 80)
    
    if len(failed) == 0 or all(err == "optional" for _, err in failed):
        print("✓ All required dependencies installed successfully!")
        print("\nPlease restart Isaac Sim for changes to take effect.")
        return 0
    else:
        print("⚠ Some dependencies failed to install.")
        print("Please check the errors above and install manually if needed.")
        return 1

if __name__ == "__main__":
    try:
        exit_code = install_dependencies()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\nInstallation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

