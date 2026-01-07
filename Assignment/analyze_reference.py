"""
Script pour analyser l'image de référence mask_mirror.tiff
et ajuster notre méthode de morphologie mathématique
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from scipy import ndimage

def analyze_reference_mask():
    """Analyser l'image de référence pour comprendre la forme attendue"""
    
    # Charger l'image de référence
    try:
        reference_mask = cv2.imread('mask_mirror.tiff', cv2.IMREAD_GRAYSCALE)
        if reference_mask is None:
            print("Erreur: Impossible de charger mask_mirror.tiff")
            return None
            
        print(f"Image de référence chargée: {reference_mask.shape}")
        print(f"Valeurs min/max: {reference_mask.min()}/{reference_mask.max()}")
        print(f"Valeurs uniques: {np.unique(reference_mask)}")
        
        # Analyser les propriétés géométriques
        binary_ref = reference_mask > 0
        
        # Trouver les contours
        contours, _ = cv2.findContours(reference_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Calculer le centre et le rayon
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            center = (int(x), int(y))
            radius = int(radius)
            
            print(f"Centre du miroir: {center}")
            print(f"Rayon approximatif: {radius}")
            print(f"Aire: {area}")
            print(f"Périmètre: {perimeter}")
            print(f"Circularité: {4 * np.pi * area / (perimeter * perimeter):.3f}")
            
            return reference_mask, center, radius
        
    except Exception as e:
        print(f"Erreur lors de l'analyse: {e}")
        return None

def improved_morphological_correction(binary_mask, reference_center=None, reference_radius=None):
    """
    Version améliorée de la correction morphologique basée sur l'analyse de référence
    """
    
    # Étape 1: Nettoyage initial avec ouverture morphologique
    # Utiliser un élément structurant elliptique plus petit pour préserver la forme
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)
    
    # Étape 2: Remplissage des trous
    filled = ndimage.binary_fill_holes(opened).astype(np.uint8) * 255
    
    # Étape 3: Analyse des composantes connexes
    num_labels, labels = cv2.connectedComponents(filled)
    
    if num_labels > 1:
        # Trouver la composante la plus proche du centre attendu
        best_component = 1
        best_score = float('inf')
        
        for i in range(1, num_labels):
            component_mask = (labels == i).astype(np.uint8)
            
            # Calculer le centre de masse de la composante
            moments = cv2.moments(component_mask)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                
                # Score basé sur la taille et la position
                area = np.sum(component_mask)
                
                if reference_center is not None:
                    # Distance au centre de référence
                    dist_to_ref = np.sqrt((cx - reference_center[0])**2 + (cy - reference_center[1])**2)
                    # Score combinant taille et proximité au centre attendu
                    score = dist_to_ref / np.sqrt(area)
                else:
                    # Si pas de référence, privilégier la plus grande composante
                    score = -area
                
                if score < best_score:
                    best_score = score
                    best_component = i
        
        # Garder seulement la meilleure composante
        result_mask = (labels == best_component).astype(np.uint8) * 255
    else:
        result_mask = filled
    
    # Étape 4: Lissage final avec fermeture morphologique
    # Utiliser un élément structurant plus grand pour lisser le contour
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_CLOSE, kernel_close)
    
    # Étape 5: Contrainte de forme circulaire (optionnelle)
    if reference_center is not None and reference_radius is not None:
        # Créer un masque circulaire de référence
        h, w = result_mask.shape
        y, x = np.ogrid[:h, :w]
        circular_mask = ((x - reference_center[0])**2 + (y - reference_center[1])**2 <= 
                        (reference_radius * 1.1)**2).astype(np.uint8) * 255
        
        # Appliquer la contrainte circulaire
        result_mask = cv2.bitwise_and(result_mask, circular_mask)
    
    return result_mask

def test_improved_method():
    """Tester la méthode améliorée"""
    
    # Analyser l'image de référence
    ref_analysis = analyze_reference_mask()
    
    if ref_analysis is None:
        print("Impossible d'analyser l'image de référence")
        return
    
    reference_mask, ref_center, ref_radius = ref_analysis
    
    # Charger l'image filtrée (si disponible)
    try:
        filtered_image = cv2.imread('clouds_filtering.tiff', cv2.IMREAD_GRAYSCALE)
        if filtered_image is None:
            print("Image clouds_filtering.tiff non trouvée, création d'un exemple")
            # Créer une image d'exemple pour le test
            filtered_image = np.ones((1000, 1000), dtype=np.uint8) * 128
            # Ajouter un cercle brillant au centre
            cv2.circle(filtered_image, (500, 500), 300, 200, -1)
    except:
        print("Création d'une image d'exemple")
        filtered_image = np.ones((1000, 1000), dtype=np.uint8) * 128
        cv2.circle(filtered_image, (500, 500), 300, 200, -1)
    
    # Binarisation
    _, binary_mask = cv2.threshold(filtered_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Appliquer la méthode améliorée
    improved_mask = improved_morphological_correction(binary_mask, ref_center, ref_radius)
    
    # Visualisation
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(reference_mask, cmap='gray')
    axes[0, 0].set_title('Masque de référence')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(filtered_image, cmap='gray')
    axes[0, 1].set_title('Image filtrée')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(binary_mask, cmap='gray')
    axes[1, 0].set_title('Binarisation')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(improved_mask, cmap='gray')
    axes[1, 1].set_title('Masque amélioré')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('comparison_masks.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Sauvegarder le résultat amélioré
    cv2.imwrite('improved_mask_mirror.tiff', improved_mask)
    print("Masque amélioré sauvegardé: improved_mask_mirror.tiff")

if __name__ == "__main__":
    test_improved_method()
