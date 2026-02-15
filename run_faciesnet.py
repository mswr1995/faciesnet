#!/usr/bin/env python3
"""
Simple runner script for FaciesNet commands.
Handles execution with minimal dependencies.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    # Import and run main
    from src.main import main
    main()