"""
MINES SAINT-ETIENNE - Toolbox Image analysis and processing
Final Exam: All-sky imagers for contrail observation
EL HACHIMI Mohamed Aymane

This script provides solutions for the practical exam on sky image analysis
for contrail detection using Reuniwatt's all-sky imager data.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from scipy import ndimage
import os

class SkyImageAnalyzer:
    """
    Class for analyzing sky images to detect contrails and process all-sky imager data.
    """

    def __init__(self, video_path):
        """
        Initialize the analyzer with video path.

        Args:
            video_path (str): Path to the sky video file
        """
        self.video_path = video_path
        self.frames = []
        self.video_array = None
        self.filtered_image = None
        self.mirror_mask = None
        self.sun_mask = None

    def load_video(self):
        """
        Load video frames using OpenCV as specified in the appendix.

        Returns:
            np.ndarray: Video array with shape (n_frames, height, width, channels)
        """
        cap = cv2.VideoCapture(self.video_path)

        # Check if opened successfully
        if not cap.isOpened():
            raise IOError("Error opening video file")

        # Store frames in a list
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)  

        cap.release()
        self.frames = frames
        self.video_array = np.stack(frames, axis=0)

        print(f"Loaded {len(frames)} frames with shape {self.video_array.shape}")
        return self.video_array

    def clouds_filtering(self):
        """
        Question 1 : Clouds filtering

        Turns the video into a filtered gray-scale image of the scene without moving clouds.
        Clouds are treated as time-varying noise.

        Returns:
            np.ndarray: Filtered grayscale image without clouds
        """
        if self.video_array is None:
            raise ValueError("Video must be loaded first")

        # Convert BGR to grayscale for all frames
        gray_frames = []
        for frame in self.video_array:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_frames.append(gray)

        gray_video = np.stack(gray_frames, axis=0)

        # Method: Temporal median filtering
        # Since clouds are moving (time-varying noise), the median over time
        # will give us the static background without the moving clouds
        self.filtered_image = np.median(gray_video, axis=0).astype(np.uint8)

        print("Clouds filtering completed using temporal median filtering")
        return self.filtered_image

    def binarization(self):
        """
        Question 2 : Binarization

        Turns the filtered image into a mask for identifying the mirror.

        Returns:
            np.ndarray: Binary mask for mirror detection
        """
        if self.filtered_image is None:
            raise ValueError("Filtered image must be created first")

        # Method: Otsu's thresholding
        # The mirror (sky dome) should have different intensity than the surroundings
        _, binary_mask = cv2.threshold(self.filtered_image, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        print("Binarization completed using Otsu's thresholding")
        return binary_mask

    def morphological_correction(self, binary_mask):
        """
        Question 3 : Morphological correction

        Uses Mathematical Morphology to correct the mask and get only one
        approximately spherical object (the mirror).

        Args:
            binary_mask (np.ndarray): Binary mask from binarization

        Returns:
            np.ndarray: Corrected mask with single spherical object
        """
        # Step 1: Morphological opening to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        # Step 2: Fill holes in the mask
        filled = ndimage.binary_fill_holes(opened).astype(np.uint8) * 255

        # Step 3: Find connected components and keep the largest one
        num_labels, labels = cv2.connectedComponents(filled)

        if num_labels > 1:  # Background is label 0
            # Find the largest component (excluding background)
            component_sizes = []
            for i in range(1, num_labels):
                size = np.sum(labels == i)
                component_sizes.append((size, i))

            # Keep only the largest component
            largest_size, largest_label = max(component_sizes)
            self.mirror_mask = (labels == largest_label).astype(np.uint8) * 255
        else:
            self.mirror_mask = filled

        # Step 4: Morphological closing to smooth the boundary
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        self.mirror_mask = cv2.morphologyEx(self.mirror_mask, cv2.MORPH_CLOSE, kernel_close)

        print("Morphological correction completed")
        return self.mirror_mask

    def sun_segmentation(self, sun_position=(850, 850), intensity_threshold=105):
        """
        Question 4 : Sun segmentation

        Locates the sun and its neighborhood based on position and intensity.

        Args:
            sun_position (tuple): Expected sun position (x, y)
            intensity_threshold (int): Minimum intensity for sun pixels

        Returns:
            np.ndarray: Binary mask identifying the sun and its neighborhood
        """
        if self.filtered_image is None:
            raise ValueError("Filtered image must be created first")

        # Create sun mask based on intensity and proximity to expected position
        sun_mask = np.zeros_like(self.filtered_image, dtype=np.uint8)

        # Method 1: Intensity-based detection
        high_intensity_mask = self.filtered_image > intensity_threshold

        # Method 2: Distance-based region around expected sun position
        y_center, x_center = sun_position
        y, x = np.ogrid[:self.filtered_image.shape[0], :self.filtered_image.shape[1]]
        distance_from_sun = np.sqrt((x - x_center)**2 + (y - y_center)**2)

        # Define sun neighborhood radius (adjust based on image size)
        sun_radius = 100  # pixels
        distance_mask = distance_from_sun <= sun_radius

        # Combine intensity and distance criteria
        sun_region = high_intensity_mask & distance_mask

        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        sun_region = cv2.morphologyEx(sun_region.astype(np.uint8) * 255,
                                    cv2.MORPH_CLOSE, kernel)

        # Fill holes and smooth
        self.sun_mask = ndimage.binary_fill_holes(sun_region).astype(np.uint8) * 255

        print(f"Sun segmentation completed at position {sun_position}")
        return self.sun_mask

    def clouds_segmentation_and_quantification(self, cloud_threshold=1):
        """
        Question 5 : Clouds segmentation and quantification

        Segments clouds and quantifies their density as a function of frame index.
        A pixel is considered as cloud if the difference between its value and
        the average value over the video at the same location is greater than 1.

        Args:
            cloud_threshold (int): Threshold for cloud detection

        Returns:
            tuple: (cloud_masks, cloud_density_curve)
        """
        if self.video_array is None:
            raise ValueError("Video must be loaded first")

        # Convert all frames to grayscale
        gray_frames = []
        for frame in self.video_array:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_frames.append(gray)

        gray_video = np.stack(gray_frames, axis=0)

        # Compute temporal average for each pixel
        temporal_average = np.mean(gray_video, axis=0)

        # Detect clouds in each frame
        cloud_masks = []
        cloud_density_curve = []

        for i, frame in enumerate(gray_video):
            # Cloud detection: |frame - average| > threshold
            cloud_mask = np.abs(frame.astype(np.float32) - temporal_average) > cloud_threshold

            # Apply mirror mask to consider only sky region
            if self.mirror_mask is not None:
                sky_region = self.mirror_mask > 0
                cloud_mask = cloud_mask & sky_region

            # Exclude sun region if available
            if self.sun_mask is not None:
                sun_region = self.sun_mask > 0
                cloud_mask = cloud_mask & (~sun_region)

            cloud_masks.append(cloud_mask.astype(np.uint8) * 255)

            # Calculate cloud density (percentage of sky covered by clouds)
            if self.mirror_mask is not None:
                sky_pixels = np.count_nonzero(self.mirror_mask > 0)
                if self.sun_mask is not None:
                    sun_pixels = np.count_nonzero((self.mirror_mask > 0) & (self.sun_mask > 0))
                    sky_pixels -= sun_pixels

                cloud_pixels = np.count_nonzero(cloud_mask)
                density = (cloud_pixels / sky_pixels) * 100 if sky_pixels > 0 else 0
            else:
                total_pixels = cloud_mask.size
                cloud_pixels = np.count_nonzero(cloud_mask)
                density = (cloud_pixels / total_pixels) * 100

            cloud_density_curve.append(density)

        print("Cloud segmentation and quantification completed")
        return cloud_masks, cloud_density_curve

    def visualize_results(self, save_results=True):
        """
        Visualize and save all processing results.

        Args:
            save_results (bool): Whether to save result images
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Original frame
        if len(self.frames) > 0:
            axes[0, 0].imshow(cv2.cvtColor(self.frames[0], cv2.COLOR_BGR2RGB))
            axes[0, 0].set_title('Original Frame')
            axes[0, 0].axis('off')

        # Filtered image (clouds removed)
        if self.filtered_image is not None:
            axes[0, 1].imshow(self.filtered_image, cmap='gray')
            axes[0, 1].set_title('Clouds Filtering Result')
            axes[0, 1].axis('off')

            if save_results:
                cv2.imwrite('result_clouds_filtering.tiff', self.filtered_image)

        # Mirror mask
        if self.mirror_mask is not None:
            axes[0, 2].imshow(self.mirror_mask, cmap='gray')
            axes[0, 2].set_title('Mirror Mask')
            axes[0, 2].axis('off')

            if save_results:
                cv2.imwrite('result_mask_mirror.tiff', self.mirror_mask)

        # Sun mask
        if self.sun_mask is not None:
            axes[1, 0].imshow(self.sun_mask, cmap='gray')
            axes[1, 0].set_title('Sun Mask')
            axes[1, 0].axis('off')

            if save_results:
                cv2.imwrite('result_mask_sun.tiff', self.sun_mask)

        # Cloud density curve
        try:
            _, cloud_density = self.clouds_segmentation_and_quantification()
            axes[1, 1].plot(cloud_density)
            axes[1, 1].set_title('Cloud Density Over Time')
            axes[1, 1].set_xlabel('Frame Index')
            axes[1, 1].set_ylabel('Cloud Density (%)')
            axes[1, 1].grid(True)
        except:
            axes[1, 1].text(0.5, 0.5, 'Cloud analysis\nnot available',
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Cloud Density Analysis')

        # Combined result
        if self.filtered_image is not None and self.mirror_mask is not None:
            combined = self.filtered_image.copy()
            if self.sun_mask is not None:
                combined[self.sun_mask > 0] = 255  # Highlight sun region
            axes[1, 2].imshow(combined, cmap='gray')
            axes[1, 2].set_title('Final Result')
            axes[1, 2].axis('off')

        plt.tight_layout()
        if save_results:
            plt.savefig('analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """
    Main function to run the complete sky image analysis pipeline.
    """
    print("=== MINES SAINT-ETIENNE Sky Image Analysis ===")
    print("Final Exam: All-sky imagers for contrail observation\n")

    # Initialize analyzer
    video_path = "SkyVideo.avi"
    if not os.path.exists(video_path):
        print(f"Error: Video file {video_path} not found!")
        return

    analyzer = SkyImageAnalyzer(video_path)

    try:
        # Load video
        print("Step 1: Loading video...")
        analyzer.load_video()

        # Question 1: Clouds filtering
        print("\nStep 2: Question 1 - Clouds filtering...")
        filtered_image = analyzer.clouds_filtering()

        # Question 2: Binarization
        print("\nStep 3: Question 2 - Binarization...")
        binary_mask = analyzer.binarization()

        # Question 3: Morphological correction
        print("\nStep 4: Question 3 - Morphological correction...")
        mirror_mask = analyzer.morphological_correction(binary_mask)

        # Question 4: Sun segmentation
        print("\nStep 5: Question 4 - Sun segmentation...")
        sun_mask = analyzer.sun_segmentation()

        # Question 5: Cloud analysis (bonus)
        print("\nStep 6: Question 5 (Bonus) - Cloud analysis...")
        try:
            cloud_masks, cloud_density = analyzer.clouds_segmentation_and_quantification()
            print(f"Average cloud density: {np.mean(cloud_density):.2f}%")
        except Exception as e:
            print(f"Cloud analysis failed: {e}")

        # Visualize results
        print("\nStep 7: Visualizing results...")
        analyzer.visualize_results()

        print("\n=== Analysis Complete ===")
        print("Results saved as TIFF files and analysis_results.png")

    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()