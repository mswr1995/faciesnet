"""
Data preparation module for geological facies classification.
Handles LabelMe to COCO conversion and creates proper train/validation/test splits.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.model_selection import StratifiedKFold, train_test_split
from datetime import datetime
from typing import Dict, List, Tuple, Any

from .config import Config


class StratifiedGroupKFold:
    """Custom stratified group K-fold that keeps groups together while balancing instances."""
    
    def __init__(self, n_splits=5, shuffle=True, random_state=42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
    
    def split(self, X, y=None, groups=None):
        """Generate stratified group-aware splits."""
        
        if groups is None:
            raise ValueError("groups parameter is required")
        
        # Convert to pandas for easier manipulation
        df = pd.DataFrame({
            'group': groups,
            'label': y if y is not None else [0] * len(groups)
        })
        
        # Get unique groups and their labels
        group_info = df.groupby('group')['label'].agg(['first', 'count']).reset_index()
        group_info.columns = ['group', 'label', 'size']
        
        # Sort groups by size to enable better distribution
        group_info = group_info.sort_values('size', ascending=False).reset_index(drop=True)
        
        # Set random seed for reproducibility
        np.random.seed(self.random_state)
        
        # Try stratified approach first
        try:
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
            group_splits = list(skf.split(group_info['group'], group_info['label']))
            print(f"✅ Using stratified group splitting with {self.n_splits} folds")
        except ValueError as e:
            print(f"⚠️ Stratification failed ({e}), using size-balanced approach...")
            group_splits = self._balanced_group_split(group_info)
        
        # Convert group splits back to instance-level splits
        for train_group_idx, val_group_idx in group_splits:
            train_groups = set(group_info.iloc[train_group_idx]['group'])
            val_groups = set(group_info.iloc[val_group_idx]['group'])
            
            train_mask = df['group'].isin(train_groups)
            val_mask = df['group'].isin(val_groups)
            
            train_idx = df[train_mask].index.tolist()
            val_idx = df[val_mask].index.tolist()
            
            yield train_idx, val_idx
    
    def _balanced_group_split(self, group_info):
        """Fallback method for balanced group distribution when stratification fails."""
        
        # Simple round-robin assignment to balance instance counts
        n_groups = len(group_info)
        group_indices = np.arange(n_groups)
        
        if self.shuffle:
            np.random.shuffle(group_indices)
        
        # Calculate target size per fold
        total_instances = group_info['size'].sum()
        target_per_fold = total_instances // self.n_splits
        
        folds = [[] for _ in range(self.n_splits)]
        fold_sizes = [0] * self.n_splits
        
        # Assign groups to folds using best-fit approach
        for group_idx in group_indices:
            group_size = group_info.iloc[group_idx]['size']
            
            # Find fold with smallest current size
            best_fold = np.argmin(fold_sizes)
            folds[best_fold].append(group_idx)
            fold_sizes[best_fold] += group_size
        
        # Generate train/val splits
        for val_fold in range(self.n_splits):
            val_idx = folds[val_fold]
            train_idx = [idx for fold in range(self.n_splits) if fold != val_fold for idx in folds[fold]]
            yield train_idx, val_idx


class DataPreparator:
    """Handles data preparation for geological facies classification."""
    
    def __init__(self, config: Config):
        self.config = config
        self.exclude_classes = config.EXCLUDED_CLASSES  # Use config's excluded classes
        self.excluded_images = config.get_excluded_images()  # Get list of images to exclude
        
    def load_labelme_dataset(self) -> Tuple[List[Dict], Dict[str, int]]:
        """
        Load and filter LabelMe annotation files.
        Excludes both specific classes and specific images (based on magnification).
        
        Returns:
            Tuple of (dataset, class_to_id_mapping)
        """
        json_files = sorted(self.config.RAW_DATA_DIR.glob('*.json'))
        dataset = []
        
        print(f"Processing {len(json_files)} annotation files...")
        if self.excluded_images:
            print(f"Excluding {len(self.excluded_images)} images: {self.excluded_images}")
        
        excluded_count = 0
        for json_file in json_files:
            # Check if this image should be excluded (magnification filter)
            image_name_without_ext = json_file.stem
            if image_name_without_ext in self.excluded_images:
                print(f"  Skipping {image_name_without_ext} (in exclusion list)")
                excluded_count += 1
                continue
            
            with open(json_file) as f:
                data = json.load(f)
            
            # Filter out excluded classes
            original_count = len(data['shapes'])
            data['shapes'] = [s for s in data['shapes'] if s['label'] not in self.exclude_classes]
            filtered_count = len(data['shapes'])
            
            dataset.append({
                'image_name': data['imagePath'],
                'image_width': data['imageWidth'], 
                'image_height': data['imageHeight'],
                'annotations': data['shapes']
            })
        
        print(f"Excluded {excluded_count} images due to magnification differences")
        print(f"Remaining images: {len(dataset)}")
        
        # Validate dataset after filtering
        total_annotations = sum(len(d['annotations']) for d in dataset)
        if total_annotations == 0:
            raise ValueError("No annotations remain after filtering excluded classes!")
        
        # Discover classes present in data
        discovered_classes = set(
            ann['label'] for d in dataset for ann in d['annotations']
        )
        
        # CRITICAL: Use config classes as the authoritative source
        expected_classes = set(self.config.GEOLOGICAL_CLASSES)
        
        # Validate class consistency
        missing_classes = expected_classes - discovered_classes
        unexpected_classes = discovered_classes - expected_classes
        
        if missing_classes:
            print(f"WARNING: Expected classes not found in data: {missing_classes}")
        
        if unexpected_classes:
            raise ValueError(f"CRITICAL: Unexpected classes found in data: {unexpected_classes}. "
                           f"Add them to GEOLOGICAL_CLASSES or EXCLUDED_CLASSES in config.py")
        
        # Create class mapping using CONFIG order for consistency
        class_to_id = {name: idx for idx, name in enumerate(self.config.GEOLOGICAL_CLASSES)}
        
        # Filter class mapping to only include classes present in data
        active_classes = [cls for cls in self.config.GEOLOGICAL_CLASSES if cls in discovered_classes]
        active_class_to_id = {name: idx for idx, name in enumerate(active_classes)}
        
        print(f"Loaded {len(dataset)} images, {total_annotations} annotations")
        print(f"Expected classes from config: {self.config.GEOLOGICAL_CLASSES}")
        print(f"Active classes in data: {active_classes}")
        print(f"Excluded classes: {self.exclude_classes}")
        
        if len(active_classes) < 2:
            raise ValueError(f"Need at least 2 classes for classification, found: {active_classes}")
        
        return dataset, active_class_to_id
    
    def _fix_floating_point_precision(self, value: float) -> float:
        """Fix tiny negative values caused by floating-point precision errors."""
        if abs(value) < 1e-10:
            return 0.0
        return float(value)
    
    def _polygon_to_bbox(self, points: List[List[float]]) -> List[float]:
        """
        Convert polygon points to COCO bounding box format.
        
        Args:
            points: List of [x, y] coordinates defining the polygon
            
        Returns:
            List [x, y, width, height] where (x,y) is top-left corner
        """
        points = np.array(points)
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        
        x = self._fix_floating_point_precision(x_min)
        y = self._fix_floating_point_precision(y_min)
        width = self._fix_floating_point_precision(x_max - x_min)
        height = self._fix_floating_point_precision(y_max - y_min)
        
        return [x, y, width, height]
    
    def _polygon_area(self, points: List[List[float]]) -> float:
        """
        Calculate polygon area using the Shoelace formula.
        
        Args:
            points: List of [x, y] coordinates defining the polygon
            
        Returns:
            Area in pixels squared
        """
        points = np.array(points)
        x, y = points[:, 0], points[:, 1]
        area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        
        return self._fix_floating_point_precision(area)
    
    def labelme_to_coco(self, dataset: List[Dict], class_to_id: Dict[str, int]) -> Dict[str, Any]:
        """
        Convert LabelMe format annotations to COCO format.
        
        Args:
            dataset: List of image data with LabelMe annotations
            class_to_id: Dictionary mapping class names to numeric IDs
            
        Returns:
            Dictionary in COCO format
        """
        coco = {
            'images': [],
            'annotations': [],
            # COCO format: category IDs should be 1-based, not 0-based
            'categories': [{'id': idx + 1, 'name': name} for name, idx in class_to_id.items()]
        }
        
        annotation_id = 1
        skipped_count = 0
        
        for image_id, data in enumerate(dataset, 1):
            # Add image metadata
            coco['images'].append({
                'id': image_id,
                'file_name': data['image_name'],
                'width': data['image_width'],
                'height': data['image_height']
            })
            
            # Process annotations
            for ann in data['annotations']:
                points = ann['points']
                
                # Skip invalid annotations
                if len(points) < 3:
                    print(f"Warning: Skipping invalid annotation in {data['image_name']}")
                    skipped_count += 1
                    continue
                
                # Convert to COCO format
                segmentation = [coord for point in points for coord in point]
                bbox = self._polygon_to_bbox(points)
                area = self._polygon_area(points)
                
                coco['annotations'].append({
                    'id': annotation_id,
                    'image_id': image_id,
                    'category_id': class_to_id[ann['label']] + 1,  # COCO uses 1-based category IDs
                    'segmentation': [segmentation],
                    'area': area,
                    'bbox': bbox,
                    'iscrowd': 0
                })
                annotation_id += 1
        
        if skipped_count > 0:
            print(f"Skipped {skipped_count} invalid annotations during conversion")
        
        return coco
    
    def create_data_splits(self, dataset: List[Dict]) -> Tuple[List[str], List[str], List[Dict]]:
        """
        Create stratified train/test splits and cross-validation folds.
        ENHANCED: Now supports both image-based and instance-balanced splitting strategies.
        
        Args:
            dataset: List of image data
            
        Returns:
            Tuple of (train_val_images, test_images, cv_splits_info)
        """
        # Check if we should use improved splitting strategy
        use_group_splitting = getattr(self.config, 'USE_GROUP_SPLITTING', True)
        
        if use_group_splitting:
            print("🔧 Using IMPROVED STRATIFIED GROUP K-FOLD SPLITTING")
            return self._create_group_balanced_splits(dataset)
        else:
            print("📊 Using traditional image-based splitting")
            return self._create_image_based_splits(dataset)
    
    def _create_group_balanced_splits(self, dataset: List[Dict]) -> Tuple[List[str], List[str], List[Dict]]:
        """
        Create improved splits using stratified group K-fold to balance instance counts.
        """
        print("Creating instance-balanced data splits...")
        print(f"Processing {len(dataset)} images (ensuring balanced instance distribution)")
        
        # Create instance-level data for analysis
        instances = []
        for data in dataset:
            for ann in data['annotations']:
                instances.append({
                    'image_name': data['image_name'],
                    'category_name': ann['label']
                })
        
        if not instances:
            raise ValueError("No instances found in dataset!")
        
        df = pd.DataFrame(instances)
        print(f"Total instances: {len(df)}")
        
        # Calculate image-level characteristics for splitting
        image_stats = df.groupby('image_name').agg({
            'category_name': ['count', lambda x: Counter(x).most_common(1)[0][0]]
        }).reset_index()
        image_stats.columns = ['image_name', 'instance_count', 'dominant_class']
        image_stats = image_stats.sort_values('instance_count', ascending=False)
        
        print(f"Image instance distribution:")
        print(f"  Min: {image_stats['instance_count'].min()}")
        print(f"  Max: {image_stats['instance_count'].max()}")
        print(f"  Mean: {image_stats['instance_count'].mean():.1f}")
        print(f"  Std: {image_stats['instance_count'].std():.1f}")
        
        # Step 1: Create test set with balanced instance distribution AND image diversity
        total_instances = len(df)
        target_test_instances = int(total_instances * self.config.TEST_SIZE)
        target_test_images = max(3, int(len(dataset) * self.config.TEST_SIZE))  # At least 3 images, preferably 20% of images
        
        print(f"\nCreating balanced test set:")
        print(f"  Target instances: {target_test_instances} ({self.config.TEST_SIZE*100:.0f}% of {total_instances})")
        print(f"  Target images: {target_test_images} ({target_test_images/len(dataset)*100:.1f}% of {len(dataset)} images)")
        
        # Strategy: Balance both image diversity AND instance representation
        test_images = []
        test_instances = 0
        remaining_images = image_stats.copy()
        
        # Phase 1: Ensure class representation - select at least one image per major class
        class_counts = df['category_name'].value_counts()
        major_classes = class_counts[class_counts >= 50].index.tolist()  # Classes with 50+ instances
        
        for class_name in major_classes:
            if len(test_images) >= target_test_images:
                break
                
            # Find images with this class that aren't too large
            class_images = df[df['category_name'] == class_name]['image_name'].unique()
            available_images = remaining_images[remaining_images['image_name'].isin(class_images)]
            
            if not available_images.empty:
                # Prefer medium-sized images for diversity (avoid both tiny and huge images)
                median_size = remaining_images['instance_count'].median()
                available_images = available_images.copy()  # Fix pandas warning
                available_images['size_score'] = abs(available_images['instance_count'] - median_size)
                selected_idx = available_images['size_score'].idxmin()
                
                selected = remaining_images.loc[selected_idx]
                test_images.append(selected['image_name'])
                test_instances += selected['instance_count']
                remaining_images = remaining_images.drop(selected_idx)
                
                print(f"    Selected {selected['image_name']} for {class_name}: {selected['instance_count']} instances")
        
        # Phase 2: Fill remaining quota with balanced selection
        while (test_instances < target_test_instances and 
               len(test_images) < target_test_images and 
               not remaining_images.empty):
            
            # Calculate how many more instances we need
            remaining_quota = target_test_instances - test_instances
            
            # Score images by:
            # 1. How close they get us to target (preference for exact fit)
            # 2. Size diversity (prefer medium-sized to avoid extremes)
            # 3. Avoid going too far over target
            remaining_images['quota_fit'] = abs(remaining_quota - remaining_images['instance_count'])
            remaining_images['size_penalty'] = abs(remaining_images['instance_count'] - remaining_images['instance_count'].median()) / remaining_images['instance_count'].std()
            remaining_images['over_quota_penalty'] = np.where(
                remaining_images['instance_count'] > remaining_quota, 
                (remaining_images['instance_count'] - remaining_quota) * 2,  # Double penalty for overshooting
                0
            )
            
            # Combined score (lower is better)
            remaining_images['total_score'] = (
                remaining_images['quota_fit'] + 
                remaining_images['size_penalty'] + 
                remaining_images['over_quota_penalty']
            )
            
            best_idx = remaining_images['total_score'].idxmin()
            selected = remaining_images.loc[best_idx]
            
            test_images.append(selected['image_name'])
            test_instances += selected['instance_count']
            remaining_images = remaining_images.drop(best_idx)
            
            print(f"    Selected {selected['image_name']}: {selected['instance_count']} instances")
        
        # Phase 3: If we're still short and have images left, add smallest remaining images
        while (test_instances < target_test_instances * 0.9 and  # Accept 90% of target
               not remaining_images.empty and
               len(test_images) < len(dataset) - 2):  # Leave at least 2 for training
            
            # Add smallest remaining image
            smallest_idx = remaining_images['instance_count'].idxmin()
            selected = remaining_images.loc[smallest_idx]
            
            test_images.append(selected['image_name'])
            test_instances += selected['instance_count']
            remaining_images = remaining_images.drop(smallest_idx)
            
            print(f"    Added small image {selected['image_name']}: {selected['instance_count']} instances")
        
        # Remaining images for cross-validation
        cv_images = remaining_images['image_name'].tolist()
        cv_instances = total_instances - test_instances
        
        print(f"\nFINAL TEST SET COMPOSITION:")
        print(f"  Images: {len(test_images)} ({len(test_images)/len(dataset)*100:.1f}% of {len(dataset)} total)")
        print(f"  Instances: {test_instances} ({test_instances/total_instances*100:.1f}% of {total_instances} total)")
        
        # Analyze test set class distribution
        test_df = df[df['image_name'].isin(test_images)]
        test_class_dist = test_df['category_name'].value_counts()
        print(f"  Class distribution in test set:")
        for class_name in class_counts.index:
            count = test_class_dist.get(class_name, 0)
            total_class = class_counts[class_name]
            percentage = count / total_class * 100 if total_class > 0 else 0
            print(f"    {class_name}: {count}/{total_class} instances ({percentage:.1f}%)")
        
        # Analyze test set image size diversity
        test_image_sizes = [image_stats[image_stats['image_name'] == img]['instance_count'].iloc[0] for img in test_images]
        print(f"  Image size diversity:")
        print(f"    Min: {min(test_image_sizes)}, Max: {max(test_image_sizes)}, Mean: {np.mean(test_image_sizes):.1f}")
        print(f"    Std: {np.std(test_image_sizes):.1f} (vs dataset std: {image_stats['instance_count'].std():.1f})")
        
        print(f"\nCV set: {len(cv_images)} images, {cv_instances} instances ({cv_instances/total_instances*100:.1f}%)")
        
        # Step 2: Create balanced cross-validation splits
        cv_df = df[df['image_name'].isin(cv_images)].reset_index(drop=True)
        cv_image_stats = image_stats[image_stats['image_name'].isin(cv_images)].reset_index(drop=True)
        
        # Prepare data for stratified group K-fold
        groups = cv_df['image_name'].tolist()
        labels = cv_df['image_name'].map(
            cv_image_stats.set_index('image_name')['dominant_class']
        ).tolist()
        
        # Create stratified group splitter
        max_folds = min(self.config.CV_FOLDS, len(cv_images))
        sgkf = StratifiedGroupKFold(
            n_splits=max_folds, 
            shuffle=True, 
            random_state=self.config.SPLIT_RANDOM_STATE
        )
        
        # Generate cross-validation splits
        splits_info = []
        print(f"\nCreating {max_folds} balanced CV folds...")
        
        for fold, (train_idx, val_idx) in enumerate(sgkf.split(cv_df, labels, groups), 1):
            train_images = cv_df.iloc[train_idx]['image_name'].unique().tolist()
            val_images = cv_df.iloc[val_idx]['image_name'].unique().tolist()
            
            train_instances = len(cv_df.iloc[train_idx])
            val_instances = len(cv_df.iloc[val_idx])
            
            # Calculate class distributions
            train_classes = cv_df.iloc[train_idx]['category_name'].value_counts()
            val_classes = cv_df.iloc[val_idx]['category_name'].value_counts()
            
            print(f"\nFold {fold}:")
            print(f"  Train: {len(train_images)} images, {train_instances} instances")
            print(f"  Val:   {len(val_images)} images, {val_instances} instances")
            print(f"  Ratio: {train_instances/val_instances:.1f}:1")
            
            splits_info.append({
                'fold': fold,
                'train': train_images,
                'val': val_images
            })
        
        # Verify no data leakage
        cv_image_set = set(cv_images)
        test_image_set = set(test_images)
        overlap = cv_image_set.intersection(test_image_set)
        
        if overlap:
            raise ValueError(f"CRITICAL: Data leakage detected! {len(overlap)} images in both CV and test sets!")
        
        print("\n✅ IMPROVED SPLITS CREATED SUCCESSFULLY!")
        print(f"  - Cross-validation: {len(cv_images)} images ({max_folds} folds)")
        print(f"  - Hold-out test: {len(test_images)} images")
        print("  - Verified: No data leakage between CV and test sets")
        print("  - Improved: Balanced instance distribution across folds")
        
        return cv_images, test_images, splits_info
    
    def _create_image_based_splits(self, dataset: List[Dict]) -> Tuple[List[str], List[str], List[Dict]]:
        """
        Original image-based splitting strategy (kept for compatibility).
        """
        print("Creating data splits to prevent data leakage...")
        print(f"Processing {len(dataset)} images (ensuring NO images are excluded)")
        
        # Create image-level labels for stratification
        image_labels = []
        image_names = [d['image_name'] for d in dataset]
        
        for data in dataset:
            if data['annotations']:
                classes_in_image = [ann['label'] for ann in data['annotations']]
                dominant_class = Counter(classes_in_image).most_common(1)[0][0]
                image_labels.append(dominant_class)
            else:
                image_labels.append('empty')
        
        # Check class distribution for stratification feasibility
        label_counts = Counter(image_labels)
        print(f"Image label distribution: {label_counts}")
        
        # For small datasets, be more permissive with stratification
        min_samples = min(label_counts.values()) if label_counts else 0
        total_images = len(image_names)
        
        # Calculate minimum test set size (at least 1 image, but respect test_size)
        min_test_size = max(1, int(total_images * self.config.TEST_SIZE))
        max_test_size = total_images - 2  # Leave at least 2 for training
        actual_test_size = min(min_test_size, max_test_size)
        
        print(f"Dataset size: {total_images} images")
        print(f"Target test size: {actual_test_size} images ({actual_test_size/total_images*100:.1f}%)")
        
        # Try stratified splitting first, but be prepared to fall back
        stratify_labels = None
        if (self.config.USE_STRATIFIED and 
            min_samples >= 2 and 
            total_images >= 4):  # Need at least 4 images for meaningful stratification
            stratify_labels = image_labels
            print("Using stratified splitting")
        else:
            print("WARNING: Using random splitting (dataset too small or unbalanced for stratification)")
        
        # Perform the split with guaranteed inclusion of all images
        try:
            train_val_images, test_images, train_val_labels, test_labels = train_test_split(
                image_names, image_labels, 
                test_size=actual_test_size,
                random_state=self.config.SPLIT_RANDOM_STATE,
                stratify=stratify_labels
            )
        except ValueError as e:
            print(f"WARNING: Stratification failed ({e}), using random split...")
            train_val_images, test_images, train_val_labels, test_labels = train_test_split(
                image_names, image_labels, 
                test_size=actual_test_size,
                random_state=self.config.SPLIT_RANDOM_STATE,
                stratify=None
            )
        
        # CRITICAL: Verify all images are included
        all_split_images = set(train_val_images + test_images)
        original_images = set(image_names)
        missing_images = original_images - all_split_images
        
        if missing_images:
            print(f"CRITICAL ERROR: {len(missing_images)} images missing from splits!")
            for img in missing_images:
                print(f"   Missing: {img}")
            raise ValueError(f"Data loss detected! {len(missing_images)} images not in any split")
        
        print(f"SUCCESS: All {len(original_images)} images successfully included in splits")
        
        # Create cross-validation splits with adaptive fold count for small datasets
        n_train_val = len(train_val_images)
        max_folds = min(self.config.CV_FOLDS, n_train_val)  # Can't have more folds than images
        
        if max_folds < self.config.CV_FOLDS:
            print(f"WARNING: Reducing CV folds from {self.config.CV_FOLDS} to {max_folds} (limited by dataset size)")
        
        # Try stratified CV first
        try:
            if stratify_labels and max_folds >= 2:
                skf = StratifiedKFold(n_splits=max_folds, shuffle=True, random_state=self.config.SPLIT_RANDOM_STATE)
                cv_folds = list(skf.split(train_val_images, train_val_labels))
                print(f"SUCCESS: Using stratified {max_folds}-fold cross-validation")
            else:
                raise ValueError("Dataset too small for stratified CV")
        except ValueError as e:
            print(f"WARNING: Stratified CV failed ({e}), using regular KFold...")
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=max_folds, shuffle=True, random_state=self.config.SPLIT_RANDOM_STATE)
            cv_folds = list(kf.split(train_val_images))
            print(f"SUCCESS: Using regular {max_folds}-fold cross-validation")
        
        # Create fold information
        splits_info = []
        for fold, (train_idx, val_idx) in enumerate(cv_folds, 1):
            train_images = [train_val_images[i] for i in train_idx]
            val_images = [train_val_images[i] for i in val_idx]
            
            splits_info.append({
                'fold': fold,
                'train': train_images,
                'val': val_images
            })
        
        # Verify no data leakage
        cv_images = set(train_val_images)
        test_set = set(test_images)
        overlap = cv_images.intersection(test_set)
        
        if overlap:
            raise ValueError(f"CRITICAL: Data leakage detected! {len(overlap)} images in both CV and test sets!")
        
        print("Created proper splits:")
        print(f"  - Cross-validation: {len(train_val_images)} images ({len(cv_folds)} folds)")
        print(f"  - Hold-out test: {len(test_images)} images")
        print("Verified: No data leakage between CV and test sets")
        
        return train_val_images, test_images, splits_info
    
    def _create_fold_coco(self, coco_data: Dict, image_list: List[str]) -> Dict[str, Any]:
        """
        Create a COCO format file containing only specified images.
        
        Args:
            coco_data: Full COCO dataset
            image_list: List of image names to include
            
        Returns:
            Dictionary in COCO format with filtered images and annotations
        """
        # Filter images
        fold_images = [img for img in coco_data['images'] if img['file_name'] in image_list]
        
        # Get image IDs for filtering annotations
        image_ids = {img['id'] for img in fold_images}
        
        # Filter annotations
        fold_annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] in image_ids]
        
        return {
            'images': fold_images,
            'annotations': fold_annotations,
            'categories': coco_data['categories']
        }
    
    def save_coco_splits(self, coco_data: Dict, splits_info: List[Dict], 
                        test_images: List[str]) -> None:
        """
        Save COCO files for each split.
        
        Args:
            coco_data: Full COCO dataset
            splits_info: Cross-validation split information
            test_images: Test set image names
        """
        coco_dir = self.config.PROCESSED_COCO_DIR
        coco_dir.mkdir(parents=True, exist_ok=True)
        
        print("Saving COCO files for each split...")
        
        # Save cross-validation folds
        for split in splits_info:
            fold = split['fold']
            
            # Training set
            train_coco = self._create_fold_coco(coco_data, split['train'])
            train_path = coco_dir / f'fold{fold}_train.json'
            with open(train_path, 'w') as f:
                json.dump(train_coco, f, indent=2)
            
            # Validation set
            val_coco = self._create_fold_coco(coco_data, split['val'])
            val_path = coco_dir / f'fold{fold}_val.json'
            with open(val_path, 'w') as f:
                json.dump(val_coco, f, indent=2)
            
            print(f"  Fold {fold}: {len(train_coco['images'])} train, {len(val_coco['images'])} val images")
        
        # Save test set
        test_coco = self._create_fold_coco(coco_data, test_images)
        test_path = coco_dir / 'test_set.json'
        with open(test_path, 'w') as f:
            json.dump(test_coco, f, indent=2)
        
        # Save complete dataset
        full_path = coco_dir / 'full_dataset.json'
        with open(full_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"  Test set: {len(test_coco['images'])} images (ISOLATED)")
        print(f"Saved COCO files to {coco_dir}")
    
    def save_split_metadata(self, splits_info: List[Dict], test_images: List[str], 
                          class_to_id: Dict[str, int]) -> None:
        """
        Save comprehensive split information for reproducibility.
        
        Args:
            splits_info: Cross-validation split information
            test_images: Test set image names
            class_to_id: Class name to ID mapping
        """
        splits_dir = self.config.PROJECT_ROOT / 'data' / 'processed' / 'splits'
        splits_dir.mkdir(parents=True, exist_ok=True)
        splits_file = splits_dir / 'fold_splits.json'
        
        split_data = {
            'n_folds': len(splits_info),
            'random_state': self.config.SPLIT_RANDOM_STATE,
            'created': datetime.now().isoformat(),
            'class_mapping': class_to_id,
            'cv_splits': splits_info,
            'test_set': test_images,
            'excluded_classes': self.exclude_classes,
            'note': 'Test set must NEVER be used for training or validation!',
            'split_strategy': {
                'method': 'stratified_group_kfold' if getattr(self.config, 'USE_GROUP_SPLITTING', True) else 'stratified',
                'test_size': self.config.TEST_SIZE,
                'cv_folds': self.config.CV_FOLDS,
                'stratification': 'instance_balanced' if getattr(self.config, 'USE_GROUP_SPLITTING', True) else 'dominant_class_per_image',
                'random_state': self.config.SPLIT_RANDOM_STATE,
                'group_aware': getattr(self.config, 'USE_GROUP_SPLITTING', True)
            }
        }
        
        with open(splits_file, 'w') as f:
            json.dump(split_data, f, indent=2)
        
        print(f"Split metadata saved to {splits_file}")
    
    def prepare_complete_dataset(self) -> Dict[str, Any]:
        """
        Execute complete data preparation pipeline.
        
        Returns:
            Summary of preparation results
        """
        print("Starting complete data preparation pipeline...")
        
        # Load dataset
        dataset, class_to_id = self.load_labelme_dataset()
        
        # Convert to COCO format
        print("Converting LabelMe annotations to COCO format...")
        coco_data = self.labelme_to_coco(dataset, class_to_id)
        print(f"Converted to COCO format: {len(coco_data['images'])} images, {len(coco_data['annotations'])} annotations")
        
        # Create data splits
        train_val_images, test_images, splits_info = self.create_data_splits(dataset)
        
        # Save COCO files
        self.save_coco_splits(coco_data, splits_info, test_images)
        
        # Save metadata
        self.save_split_metadata(splits_info, test_images, class_to_id)
        
        # Return summary
        summary = {
            'total_images': len(dataset),
            'total_annotations': len(coco_data['annotations']),
            'active_classes': len(class_to_id),
            'cv_folds': len(splits_info),
            'test_images': len(test_images),
            'class_mapping': class_to_id,
            'excluded_classes': self.exclude_classes
        }
        
        print("=" * 60)
        print("DATA PREPARATION COMPLETE")
        print("=" * 60)
        print(f"Total images: {summary['total_images']}")
        print(f"Total annotations: {summary['total_annotations']}")
        print(f"Active classes: {summary['active_classes']}")
        print(f"Cross-validation folds: {summary['cv_folds']}")
        print(f"Hold-out test images: {summary['test_images']}")
        print("CRITICAL: Test set isolated - no data leakage!")
        print("=" * 60)
        
        return summary
    
    def validate_prepared_data(self) -> Dict[str, Any]:
        """
        Validate the prepared COCO data for consistency and completeness.
        
        Returns:
            Validation report with any issues found
        """
        validation_report = {
            'valid': True,
            'issues': [],
            'warnings': [],
            'statistics': {}
        }
        
        coco_dir = self.config.PROCESSED_COCO_DIR
        
        # Check if files exist
        required_files = ['test_set.json', 'full_dataset.json']
        for i in range(1, 6):
            required_files.extend([f'fold{i}_train.json', f'fold{i}_val.json'])
        
        missing_files = []
        for filename in required_files:
            filepath = coco_dir / filename
            if not filepath.exists():
                missing_files.append(filename)
        
        if missing_files:
            validation_report['valid'] = False
            validation_report['issues'].append(f"Missing files: {missing_files}")
            return validation_report
        
        # Validate test set isolation
        try:
            test_data = json.loads((coco_dir / 'test_set.json').read_text())
            test_images = set(img['file_name'] for img in test_data['images'])
            
            for i in range(1, 6):
                train_data = json.loads((coco_dir / f'fold{i}_train.json').read_text())
                val_data = json.loads((coco_dir / f'fold{i}_val.json').read_text())
                
                train_images = set(img['file_name'] for img in train_data['images'])
                val_images = set(img['file_name'] for img in val_data['images'])
                
                # Check for leakage
                train_test_overlap = train_images.intersection(test_images)
                val_test_overlap = val_images.intersection(test_images)
                
                if train_test_overlap:
                    validation_report['valid'] = False
                    validation_report['issues'].append(
                        f"Fold {i}: Training set leakage with test set: {len(train_test_overlap)} images"
                    )
                
                if val_test_overlap:
                    validation_report['valid'] = False
                    validation_report['issues'].append(
                        f"Fold {i}: Validation set leakage with test set: {len(val_test_overlap)} images"
                    )
            
            # Collect statistics
            validation_report['statistics'] = {
                'test_images': len(test_images),
                'total_folds': 5,
                'files_checked': len(required_files)
            }
            
        except Exception as e:
            validation_report['valid'] = False
            validation_report['issues'].append(f"Error during validation: {str(e)}")
        
        return validation_report