"""
Test script for the sky image analysis
"""

import sys
import os

# Add current directory to path
sys.path.append('.')

try:
    from sky_image_analysis import SkyImageAnalyzer, main
    print("Successfully imported sky_image_analysis module")
    
    # Check if video file exists
    if os.path.exists("SkyVideo.avi"):
        print("Video file found: SkyVideo.avi")
        
        # Run the main analysis
        print("\nStarting analysis...")
        main()
        
    else:
        print("Video file SkyVideo.avi not found in current directory")
        print("Available files:")
        for file in os.listdir('.'):
            print(f"  - {file}")
            
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all required packages are installed:")
    print("  pip install opencv-python numpy matplotlib scikit-image scipy")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
