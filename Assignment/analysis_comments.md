# Question 6: Code Comments and Results Discussion

## Overview
This document provides detailed comments on the code implementation and discusses the results for each step of the sky image analysis for contrail observation.

## Question 1: Clouds Filtering (5 points)

### Method Used: Temporal Median Filtering
**Rationale:** Since clouds are moving objects (time-varying noise) while the static background (sky dome, horizon, etc.) remains constant, temporal median filtering effectively removes the moving clouds while preserving the static scene.

**Implementation:**
```python
def clouds_filtering(self):
    # Convert all frames to grayscale
    gray_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in self.video_array]
    gray_video = np.stack(gray_frames, axis=0)
    
    # Temporal median filtering removes moving objects (clouds)
    self.filtered_image = np.median(gray_video, axis=0).astype(np.uint8)
```

**Advantages:**
- Robust to outliers (moving clouds)
- Preserves static structures
- Simple and computationally efficient

**Results Discussion:**
The temporal median effectively removes moving clouds, revealing the underlying sky dome structure. The resulting image shows clear boundaries between the mirror (sky dome) and surrounding structures.

## Question 2: Binarization (3 points)

### Method Used: Otsu's Thresholding
**Rationale:** Otsu's method automatically determines the optimal threshold by maximizing inter-class variance, making it ideal for separating the sky dome from background structures.

**Implementation:**
```python
def binarization(self):
    _, binary_mask = cv2.threshold(self.filtered_image, 0, 255, 
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```

**Advantages:**
- Automatic threshold selection
- Optimal for bimodal distributions
- No manual parameter tuning required

**Results Discussion:**
Otsu's thresholding successfully separates the bright sky dome from darker surrounding structures, creating a binary mask suitable for further morphological processing.

## Question 3: Morphological Correction (6 points)

### Method Used: Multi-step Morphological Operations
**Rationale:** The binary mask from thresholding may contain noise, holes, and multiple disconnected components. A systematic approach using mathematical morphology ensures we obtain a single, clean spherical object.

**Implementation Steps:**
1. **Morphological Opening:** Removes small noise and disconnected pixels
2. **Hole Filling:** Fills internal holes using `scipy.ndimage.binary_fill_holes`
3. **Connected Components Analysis:** Identifies and keeps only the largest component
4. **Morphological Closing:** Smooths the boundary and fills small gaps

```python
def morphological_correction(self, binary_mask):
    # Step 1: Remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    
    # Step 2: Fill holes
    filled = ndimage.binary_fill_holes(opened).astype(np.uint8) * 255
    
    # Step 3: Keep largest component
    num_labels, labels = cv2.connectedComponents(filled)
    # ... (component selection logic)
    
    # Step 4: Smooth boundary
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    self.mirror_mask = cv2.morphologyEx(self.mirror_mask, cv2.MORPH_CLOSE, kernel_close)
```

**Advantages:**
- Systematic noise removal
- Ensures single connected component
- Preserves spherical shape
- Robust to various image conditions

**Results Discussion:**
The morphological correction successfully produces a clean, approximately spherical mask representing the sky dome mirror. The elliptical structuring elements preserve the circular nature of the mirror while removing artifacts.

## Question 4: Sun Segmentation (4 points)

### Method Used: Combined Intensity and Spatial Criteria
**Rationale:** The sun appears as a high-intensity region at a known approximate location. Combining intensity thresholding with spatial constraints ensures accurate sun detection.

**Implementation:**
```python
def sun_segmentation(self, sun_position=(850, 850), intensity_threshold=105):
    # Intensity-based detection
    high_intensity_mask = self.filtered_image > intensity_threshold
    
    # Distance-based region around expected position
    distance_from_sun = np.sqrt((x - x_center)**2 + (y - y_center)**2)
    distance_mask = distance_from_sun <= sun_radius
    
    # Combine criteria
    sun_region = high_intensity_mask & distance_mask
```

**Advantages:**
- Uses prior knowledge of sun position
- Robust to intensity variations
- Prevents false positives from other bright objects

**Results Discussion:**
The combined approach successfully identifies the sun region while avoiding false detections from other bright areas in the image. The morphological post-processing ensures a clean, connected sun mask.

## Question 5: Cloud Segmentation and Quantification (Bonus - 2 points)

### Method Used: Temporal Difference Analysis
**Rationale:** Following the problem statement, clouds are detected by comparing each frame to the temporal average. This approach identifies moving cloud structures effectively.

**Implementation:**
```python
def clouds_segmentation_and_quantification(self, cloud_threshold=1):
    temporal_average = np.mean(gray_video, axis=0)
    
    for frame in gray_video:
        # Cloud detection criterion from problem statement
        cloud_mask = np.abs(frame.astype(np.float32) - temporal_average) > cloud_threshold
        
        # Apply spatial constraints (sky region only, exclude sun)
        if self.mirror_mask is not None:
            cloud_mask = cloud_mask & (self.mirror_mask > 0)
        if self.sun_mask is not None:
            cloud_mask = cloud_mask & (~(self.sun_mask > 0))
```

**Advantages:**
- Follows problem specification exactly
- Accounts for spatial constraints (sky region only)
- Provides quantitative density measurements
- Excludes sun region from analysis

**Results Discussion:**
The cloud density curve provides valuable temporal information about cloud coverage, enabling quantitative analysis of cloud dynamics and potential contrail detection.

## Overall System Performance

### Strengths:
1. **Modular Design:** Each processing step is independent and can be optimized separately
2. **Robust Methods:** Uses well-established image processing techniques
3. **Quantitative Output:** Provides measurable results for cloud density
4. **Spatial Awareness:** Properly handles different image regions (sky, sun, background)

### Potential Improvements:
1. **Adaptive Thresholding:** Could improve performance under varying lighting conditions
2. **Multi-scale Analysis:** Could better handle clouds of different sizes
3. **Temporal Smoothing:** Could reduce noise in cloud density measurements
4. **Machine Learning Integration:** Could improve accuracy with trained models

### Applications for Contrail Detection:
The developed pipeline provides a solid foundation for contrail observation by:
- Identifying the relevant sky region for analysis
- Removing static background elements
- Providing quantitative cloud measurements
- Enabling temporal analysis of atmospheric phenomena

This approach aligns well with Reuniwatt's requirements for early contrail detection and could be extended with additional features for operational deployment.
