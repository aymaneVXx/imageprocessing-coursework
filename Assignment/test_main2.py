"""
Script de test pour main2.py avec binarisation améliorée
"""

import sys
import os

# Add current directory to path
sys.path.append('.')

try:
    from main2 import SkyImageAnalyzer, main
    print("Successfully imported main2 module")
    
    # Check if video file exists
    if os.path.exists("SkyVideo.avi"):
        print("Video file found: SkyVideo.avi")
        
        # Check if reference mask exists
        if os.path.exists("mask_mirror.tiff"):
            print("Reference mask found: mask_mirror.tiff")
        else:
            print("Warning: Reference mask mask_mirror.tiff not found")
        
        # Run the main analysis
        print("\nStarting improved analysis with better binarization...")
        main()
        
    else:
        print("Video file SkyVideo.avi not found in current directory")
        print("Available files:")
        for file in os.listdir('.'):
            if file.endswith(('.avi', '.tiff', '.png', '.jpg')):
                print(f"  - {file}")
            
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all required packages are installed:")
    print("  pip install opencv-python numpy matplotlib scikit-image scipy")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
