"""
Feature extraction module for geological facies classification.
Extracts comprehensive features from mask regions including shape, texture, color, context,
and geological-specific descriptors for carbonate grain classification.
"""
import numpy as np
import cv2
from skimage import feature, measure, morphology, filters
from scipy import ndimage
from typing import Dict, Any


class FeatureExtractor:
    """Extracts geological features from segmented masks."""
    
    def __init__(self, lbp_radius=1, lbp_points=8, color_bins=8, texture_bins=10):
        self.lbp_radius = lbp_radius
        self.lbp_points = lbp_points
        self.color_bins = color_bins
        self.texture_bins = texture_bins
    
    def extract_mask_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        Extract comprehensive features from a mask region.
        
        Args:
            image: RGB image array
            mask: Binary mask array
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Convert mask to binary
        binary_mask = (mask > 0).astype(np.uint8)
        
        # Extract shape features
        shape_features = self._extract_shape_features(binary_mask)
        features.update(shape_features)
        
        # Extract color features
        color_features = self._extract_color_features(image, binary_mask)
        features.update(color_features)
        
        # Extract texture features
        texture_features = self._extract_texture_features(image, binary_mask)
        features.update(texture_features)
        
        # Extract context features
        context_features = self._extract_context_features(image, binary_mask)
        features.update(context_features)
        
        # Extract geological-specific features
        geological_features = self._extract_geological_features(image, binary_mask)
        features.update(geological_features)
        
        return features
    
    def _extract_shape_features(self, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract shape-based features from binary mask."""
        features = {}
        
        try:
            labeled_mask = measure.label(binary_mask)
            props = measure.regionprops(labeled_mask)
            
            if props:
                prop = props[0]
                features['area'] = prop.area
                features['perimeter'] = prop.perimeter
                features['circularity'] = (4 * np.pi * prop.area) / (prop.perimeter ** 2 + 1e-10)
                features['solidity'] = prop.solidity
                features['extent'] = prop.extent
                features['eccentricity'] = prop.eccentricity
                features['major_axis'] = prop.major_axis_length
                features['minor_axis'] = prop.minor_axis_length
                features['aspect_ratio'] = prop.major_axis_length / (prop.minor_axis_length + 1e-10)
                
                # Geological shape descriptors
                features['geological_roundness'] = self._calculate_roundness(binary_mask, prop)
                features['sphericity'] = self._calculate_sphericity(prop.area, prop.perimeter)
                features['surface_roughness'] = self._calculate_surface_roughness(binary_mask, prop)
                features['convexity_defects'] = self._calculate_convexity_defects(binary_mask)
            else:
                # Default values if no regions found
                default_shape = {
                    'area': 0, 'perimeter': 0, 'circularity': 0, 'solidity': 0,
                    'extent': 0, 'eccentricity': 0, 'major_axis': 0, 'minor_axis': 0,
                    'aspect_ratio': 0, 'geological_roundness': 0, 'sphericity': 0,
                    'surface_roughness': 0, 'convexity_defects': 0
                }
                features.update(default_shape)
        except:
            # Fallback to default values on error
            default_shape = {
                'area': 0, 'perimeter': 0, 'circularity': 0, 'solidity': 0,
                'extent': 0, 'eccentricity': 0, 'major_axis': 0, 'minor_axis': 0,
                'aspect_ratio': 0, 'geological_roundness': 0, 'sphericity': 0,
                'surface_roughness': 0, 'convexity_defects': 0
            }
            features.update(default_shape)
        
        return features
    
    def _extract_color_features(self, image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract color-based features from masked region."""
        features = {}
        
        # Handle both 2D (grayscale) and 3D (RGB) images
        if len(image.shape) == 2:
            # Convert grayscale to RGB
            image = np.stack([image, image, image], axis=2)
        
        masked_region = image * binary_mask[:, :, np.newaxis]
        pixels = masked_region[binary_mask > 0]
        
        if len(pixels) > 0:
            # Mean color values
            features['mean_r'] = np.mean(pixels[:, 0])
            features['mean_g'] = np.mean(pixels[:, 1])
            features['mean_b'] = np.mean(pixels[:, 2])
            
            # Color standard deviation
            features['std_r'] = np.std(pixels[:, 0])
            features['std_g'] = np.std(pixels[:, 1])
            features['std_b'] = np.std(pixels[:, 2])
            
            # Color histograms
            hist_r, _ = np.histogram(pixels[:, 0], bins=self.color_bins, range=(0, 256))
            hist_g, _ = np.histogram(pixels[:, 1], bins=self.color_bins, range=(0, 256))
            hist_b, _ = np.histogram(pixels[:, 2], bins=self.color_bins, range=(0, 256))
            
            # Normalize histograms
            for i in range(self.color_bins):
                features[f'hist_r_{i}'] = hist_r[i] / (len(pixels) + 1e-10)
                features[f'hist_g_{i}'] = hist_g[i] / (len(pixels) + 1e-10)
                features[f'hist_b_{i}'] = hist_b[i] / (len(pixels) + 1e-10)
        else:
            # Default color features
            for channel in ['r', 'g', 'b']:
                features[f'mean_{channel}'] = 0
                features[f'std_{channel}'] = 0
            
            for i in range(self.color_bins):
                features[f'hist_r_{i}'] = 0
                features[f'hist_g_{i}'] = 0
                features[f'hist_b_{i}'] = 0
        
        return features
    
    def _extract_texture_features(self, image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract texture features using Local Binary Patterns."""
        features = {}
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        masked_gray = gray * binary_mask
        
        try:
            # Compute Local Binary Pattern
            lbp = feature.local_binary_pattern(
                masked_gray, 
                P=self.lbp_points, 
                R=self.lbp_radius, 
                method='uniform'
            )
            lbp_masked = lbp[binary_mask > 0]
            
            if len(lbp_masked) > 0:
                lbp_hist, _ = np.histogram(lbp_masked, bins=self.texture_bins, range=(0, self.texture_bins))
                
                # Normalize texture histogram
                for i in range(self.texture_bins):
                    features[f'lbp_{i}'] = lbp_hist[i] / (len(lbp_masked) + 1e-10)
            else:
                for i in range(self.texture_bins):
                    features[f'lbp_{i}'] = 0
        except:
            # Fallback to default values on error
            for i in range(self.texture_bins):
                features[f'lbp_{i}'] = 0
        
        return features
    
    def _extract_context_features(self, image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract spatial context features."""
        features = {}
        
        y_indices, x_indices = np.where(binary_mask > 0)
        
        if len(y_indices) > 0:
            bbox_x1, bbox_y1 = x_indices.min(), y_indices.min()
            bbox_x2, bbox_y2 = x_indices.max(), y_indices.max()
            
            features['bbox_width'] = bbox_x2 - bbox_x1
            features['bbox_height'] = bbox_y2 - bbox_y1
            features['bbox_aspect_ratio'] = features['bbox_width'] / (features['bbox_height'] + 1e-10)
            features['rel_pos_x'] = (bbox_x1 + bbox_x2) / (2 * image.shape[1])
            features['rel_pos_y'] = (bbox_y1 + bbox_y2) / (2 * image.shape[0])
        else:
            # Default context features
            features.update({
                'bbox_width': 0, 'bbox_height': 0, 'bbox_aspect_ratio': 0,
                'rel_pos_x': 0, 'rel_pos_y': 0
            })
        
        return features
    
    def _extract_geological_features(self, image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract geological-specific features for carbonate grain classification."""
        features = {}
        
        # Boundary analysis features
        boundary_features = self._extract_boundary_features(binary_mask)
        features.update(boundary_features)
        
        # Internal structure features
        internal_features = self._extract_internal_structure_features(image, binary_mask)
        features.update(internal_features)
        
        return features
    
    def _calculate_roundness(self, binary_mask: np.ndarray, prop) -> float:
        """Calculate geological roundness - different from circularity.
        
        Geological roundness considers surface roughness and is more sensitive
        to grain boundary irregularities than standard circularity.
        """
        try:
            # Find contours
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                return 0.0
            
            contour = max(contours, key=cv2.contourArea)
            
            # Calculate convex hull
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            
            if hull_area == 0:
                return 0.0
            
            # Geological roundness = actual_area / convex_hull_area
            # This is more sensitive to surface irregularities than circularity
            roundness = prop.area / hull_area
            
            return min(1.0, roundness)  # Clamp to [0, 1]
        except:
            return 0.0
    
    def _calculate_sphericity(self, area: float, perimeter: float) -> float:
        """Calculate sphericity - measure of how sphere-like the grain is.
        
        Uses Wadell's sphericity formula adapted for 2D projections.
        """
        try:
            if perimeter == 0:
                return 0.0
            
            # Equivalent circle radius
            equivalent_radius = np.sqrt(area / np.pi)
            
            # Sphericity = perimeter of equivalent circle / actual perimeter
            equivalent_perimeter = 2 * np.pi * equivalent_radius
            sphericity = equivalent_perimeter / perimeter
            
            return min(1.0, sphericity)  # Clamp to [0, 1]
        except:
            return 0.0
    
    def _calculate_surface_roughness(self, binary_mask: np.ndarray, prop) -> float:
        """Calculate surface roughness index.
        
        Measures grain boundary irregularity - key for distinguishing
        smooth peloids from irregular intraclasts.
        """
        try:
            # Find contours
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                return 0.0
            
            contour = max(contours, key=cv2.contourArea)
            
            # Calculate convex hull perimeter
            hull = cv2.convexHull(contour)
            hull_perimeter = cv2.arcLength(hull, True)
            actual_perimeter = cv2.arcLength(contour, True)
            
            if hull_perimeter == 0:
                return 0.0
            
            # Surface roughness = (actual_perimeter - hull_perimeter) / hull_perimeter
            roughness = (actual_perimeter - hull_perimeter) / hull_perimeter
            
            return max(0.0, roughness)  # Non-negative
        except:
            return 0.0
    
    def _calculate_convexity_defects(self, binary_mask: np.ndarray) -> float:
        """Calculate convexity defects - measures indentations and protrusions.
        
        High values indicate irregular grain boundaries (intraclasts),
        low values indicate smooth boundaries (peloids).
        """
        try:
            # Find contours
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return 0.0
            
            contour = max(contours, key=cv2.contourArea)
            
            # Calculate convexity defects
            hull = cv2.convexHull(contour, returnPoints=False)
            
            if len(hull) > 3 and len(contour) > 3:
                defects = cv2.convexityDefects(contour, hull)
                
                if defects is not None:
                    # Sum of defect depths normalized by contour area
                    total_defect_area = 0
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        total_defect_area += d / 256.0  # Convert to pixels
                    
                    contour_area = cv2.contourArea(contour)
                    if contour_area > 0:
                        return total_defect_area / contour_area
            
            return 0.0
        except:
            return 0.0
    
    def _extract_boundary_features(self, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract grain boundary characteristics.
        
        Critical for distinguishing grain types based on edge properties.
        """
        features = {}
        
        try:
            # Find boundary pixels
            boundary = binary_mask - morphology.erosion(binary_mask, morphology.disk(1))
            
            if np.sum(boundary) == 0:
                features.update({
                    'boundary_completeness': 0.0,
                    'boundary_smoothness': 0.0
                })
                return features
            
            # Boundary completeness (how well-defined the edge is)
            total_boundary_pixels = np.sum(boundary)
            expected_boundary = np.sqrt(np.sum(binary_mask)) * 2 * np.pi
            features['boundary_completeness'] = min(1.0, total_boundary_pixels / (expected_boundary + 1e-10))
            
            # Boundary smoothness using gradient analysis
            boundary_coords = np.column_stack(np.where(boundary))
            if len(boundary_coords) > 1:
                # Calculate local curvature variations
                distances = np.sqrt(np.sum(np.diff(boundary_coords, axis=0)**2, axis=1))
                smoothness = 1.0 / (1.0 + np.std(distances))
                features['boundary_smoothness'] = smoothness
            else:
                features['boundary_smoothness'] = 0.0
                
        except:
            features.update({
                'boundary_completeness': 0.0,
                'boundary_smoothness': 0.0
            })
        
        return features
    
    def _extract_internal_structure_features(self, image: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float]:
        """Extract internal grain structure features.
        
        Detects homogeneity, lamination, and other internal patterns
        critical for geological classification.
        """
        features = {}
        
        try:
            # Convert to grayscale for internal analysis
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            masked_gray = gray * binary_mask
            internal_pixels = masked_gray[binary_mask > 0]
            
            if len(internal_pixels) == 0:
                features.update({
                    'internal_homogeneity': 0.0,
                    'lamination_index': 0.0,
                    'concentric_patterns': 0.0,
                    'porosity_index': 0.0,
                    'intensity_variation': 0.0
                })
                return features
            
            # Internal homogeneity (low variation = peloid, high = intraclast)
            intensity_std = np.std(internal_pixels)
            intensity_mean = np.mean(internal_pixels)
            homogeneity = 1.0 / (1.0 + intensity_std / (intensity_mean + 1e-10))
            features['internal_homogeneity'] = homogeneity
            
            # Lamination detection using directional gradients
            # Look for preferential orientation in internal structure
            if np.sum(binary_mask) > 100:  # Only for larger grains
                sobel_x = filters.sobel_h(masked_gray)
                sobel_y = filters.sobel_v(masked_gray)
                
                internal_grad_x = sobel_x[binary_mask > 0]
                internal_grad_y = sobel_y[binary_mask > 0]
                
                if len(internal_grad_x) > 0:
                    # Calculate gradient orientation consistency
                    gradient_angles = np.arctan2(internal_grad_y, internal_grad_x)
                    angle_consistency = 1.0 - np.std(gradient_angles) / np.pi
                    features['lamination_index'] = max(0.0, angle_consistency)
                else:
                    features['lamination_index'] = 0.0
            else:
                features['lamination_index'] = 0.0
            
            # Concentric pattern detection (for ooids)
            features['concentric_patterns'] = self._detect_concentric_patterns(masked_gray, binary_mask)
            
            # Porosity index (dark spots within grain)
            threshold = np.mean(internal_pixels) - np.std(internal_pixels)
            porous_pixels = np.sum(internal_pixels < threshold)
            features['porosity_index'] = porous_pixels / len(internal_pixels)
            
            # Overall intensity variation
            features['intensity_variation'] = intensity_std / (intensity_mean + 1e-10)
            
        except:
            features.update({
                'internal_homogeneity': 0.0,
                'lamination_index': 0.0,
                'concentric_patterns': 0.0,
                'porosity_index': 0.0,
                'intensity_variation': 0.0
            })
        
        return features
    
    def _detect_concentric_patterns(self, masked_gray: np.ndarray, binary_mask: np.ndarray) -> float:
        """Detect concentric patterns typical of ooids.
        
        Uses radial intensity profiles to identify layered structure.
        """
        try:
            if np.sum(binary_mask) < 50:  # Too small for meaningful analysis
                return 0.0
            
            # Find centroid
            y_coords, x_coords = np.where(binary_mask > 0)
            center_y, center_x = np.mean(y_coords), np.mean(x_coords)
            
            # Calculate distances from center
            y_indices, x_indices = np.mgrid[:masked_gray.shape[0], :masked_gray.shape[1]]
            distances = np.sqrt((y_indices - center_y)**2 + (x_indices - center_x)**2)
            
            # Extract radial profile
            mask_distances = distances[binary_mask > 0]
            mask_intensities = masked_gray[binary_mask > 0]
            
            if len(mask_distances) < 10:
                return 0.0
            
            # Bin by distance and calculate mean intensity per ring
            max_distance = np.max(mask_distances)
            n_rings = min(10, int(max_distance))
            
            if n_rings < 3:
                return 0.0
            
            ring_intensities = []
            for i in range(n_rings):
                ring_start = (i / n_rings) * max_distance
                ring_end = ((i + 1) / n_rings) * max_distance
                
                ring_mask = (mask_distances >= ring_start) & (mask_distances < ring_end)
                if np.sum(ring_mask) > 0:
                    ring_intensities.append(np.mean(mask_intensities[ring_mask]))
            
            if len(ring_intensities) < 3:
                return 0.0
            
            # Measure oscillations in radial profile (concentric = oscillating)
            ring_intensities = np.array(ring_intensities)
            gradient = np.gradient(ring_intensities)
            sign_changes = np.sum(np.diff(np.sign(gradient)) != 0)
            
            # Normalize by number of rings
            concentricity = sign_changes / len(ring_intensities)
            
            return min(1.0, concentricity)
            
        except:
            return 0.0