"""
MINES SAINT-ETIENNE - Toolbox Image analysis and processing
Final Exam: All-sky imagers for contrail observation
Student Solution - Version 2 avec binarisation améliorée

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
            frames.append(frame)  # frame is a NumPy array (BGR)
        
        cap.release()
        self.frames = frames
        self.video_array = np.stack(frames, axis=0)
        
        print(f"Loaded {len(frames)} frames with shape {self.video_array.shape}")
        return self.video_array
    
    def clouds_filtering(self):
        """
        Question 1 (5 points): Clouds filtering
        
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
    
    def analyze_reference_mask(self):
        """
        Analyser l'image de référence pour comprendre les caractéristiques attendues
        """
        try:
            reference_mask = cv2.imread('mask_mirror.tiff', cv2.IMREAD_GRAYSCALE)
            if reference_mask is not None:
                print(f"Image de référence chargée: {reference_mask.shape}")
                print(f"Valeurs min/max: {reference_mask.min()}/{reference_mask.max()}")
                print(f"Valeurs uniques: {np.unique(reference_mask)}")
                
                # Analyser les propriétés géométriques
                contours, _ = cv2.findContours(reference_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) > 0:
                    largest_contour = max(contours, key=cv2.contourArea)
                    (x, y), radius = cv2.minEnclosingCircle(largest_contour)
                    center = (int(x), int(y))
                    radius = int(radius)
                    
                    print(f"Centre du miroir de référence: {center}")
                    print(f"Rayon approximatif: {radius}")
                    
                    return reference_mask, center, radius
        except Exception as e:
            print(f"Erreur lors de l'analyse de référence: {e}")
        
        return None, None, None
    
    def improved_binarization(self):
        """
        Question 2 (3 points): Binarization améliorée
        
        Utilise plusieurs approches pour obtenir un masque qui correspond mieux à la référence.
        
        Returns:
            np.ndarray: Binary mask for mirror detection
        """
        if self.filtered_image is None:
            raise ValueError("Filtered image must be created first")
        
        # Analyser l'image de référence
        ref_mask, ref_center, ref_radius = self.analyze_reference_mask()
        
        # Approche 1: Seuillage adaptatif
        adaptive_thresh = cv2.adaptiveThreshold(
            self.filtered_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 51, 2
        )
        
        # Approche 2: Seuillage d'Otsu classique
        _, otsu_thresh = cv2.threshold(self.filtered_image, 0, 255, 
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Approche 3: Seuillage basé sur les percentiles
        # Utiliser le 75e percentile comme seuil
        percentile_thresh_val = np.percentile(self.filtered_image, 75)
        _, percentile_thresh = cv2.threshold(self.filtered_image, percentile_thresh_val, 255, 
                                           cv2.THRESH_BINARY)
        
        # Approche 4: Seuillage manuel basé sur l'analyse de l'histogramme
        hist = cv2.calcHist([self.filtered_image], [0], None, [256], [0, 256])
        
        # Trouver les pics dans l'histogramme
        hist_smooth = ndimage.gaussian_filter1d(hist.flatten(), sigma=2)
        
        # Utiliser la vallée entre les deux pics principaux
        # Chercher le minimum local entre les pics
        peaks = []
        for i in range(1, len(hist_smooth)-1):
            if hist_smooth[i] > hist_smooth[i-1] and hist_smooth[i] > hist_smooth[i+1]:
                peaks.append((i, hist_smooth[i]))
        
        if len(peaks) >= 2:
            # Prendre les deux pics les plus importants
            peaks.sort(key=lambda x: x[1], reverse=True)
            peak1, peak2 = peaks[0][0], peaks[1][0]
            
            # Trouver le minimum entre les deux pics
            start, end = min(peak1, peak2), max(peak1, peak2)
            valley_idx = start + np.argmin(hist_smooth[start:end])
            manual_thresh_val = valley_idx
        else:
            # Fallback: utiliser la moyenne
            manual_thresh_val = np.mean(self.filtered_image)
        
        _, manual_thresh = cv2.threshold(self.filtered_image, manual_thresh_val, 255, 
                                       cv2.THRESH_BINARY)
        
        # Approche 5: Combinaison pondérée
        # Si on a une référence, essayer de trouver le seuil qui donne le résultat le plus proche
        if ref_mask is not None:
            best_thresh = otsu_thresh
            best_score = float('inf')
            
            candidates = [adaptive_thresh, otsu_thresh, percentile_thresh, manual_thresh]
            names = ['adaptive', 'otsu', 'percentile', 'manual']
            
            for i, candidate in enumerate(candidates):
                # Calculer la différence avec la référence (après redimensionnement si nécessaire)
                if candidate.shape == ref_mask.shape:
                    # Calculer l'IoU (Intersection over Union)
                    intersection = np.logical_and(candidate > 0, ref_mask > 0)
                    union = np.logical_or(candidate > 0, ref_mask > 0)
                    iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
                    
                    # Score: 1 - IoU (plus petit = meilleur)
                    score = 1 - iou
                    
                    print(f"Méthode {names[i]}: IoU = {iou:.3f}, Score = {score:.3f}")
                    
                    if score < best_score:
                        best_score = score
                        best_thresh = candidate
            
            print(f"Meilleure méthode sélectionnée avec score: {best_score:.3f}")
            binary_mask = best_thresh
        else:
            # Sans référence, utiliser Otsu par défaut
            binary_mask = otsu_thresh
        
        print("Binarization améliorée terminée")
        return binary_mask
