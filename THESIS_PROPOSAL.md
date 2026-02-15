# Thesis Proposal: Automated Carbonate Microfacies Classification Using Deep Learning and Computer Vision

## PURPOSE, IMPORTANCE, AND SCOPE OF THE THESIS

### Purpose
This thesis aims to develop an automated system for carbonate microfacies classification by integrating segmentation models (Segment Anything Model - SAM) with machine learning classifiers. The system will automatically detect and classify carbonate grains (Peloids, Ooids, Intraclasts, Broken ooids) from thin-section microscopy images, reducing manual analysis time and improving classification consistency.

### Importance

**Scientific Impact:**
- Carbonate microfacies analysis is fundamental to understanding depositional environments, diagenetic history, and reservoir quality in petroleum geology
- Manual classification is time-consuming (hours per thin section), subjective, and requires expert knowledge
- Automated systems can process large datasets consistently, enabling quantitative facies analysis at scale

**Technical Challenges:**
- Extreme class imbalance (Peloids: 83%, Broken ooids: 2%)
- Small training datasets (18 annotated images typical in specialized geological domains)
- High intra-class variability due to diagenetic alterations and imaging conditions
- Need for domain-specific feature engineering to capture geological characteristics

**Practical Applications:**
- Rapid reservoir characterization for petroleum exploration
- Standardized facies classification across multiple geological studies
- Educational tool for training geology students
- Foundation for quantitative carbonate sedimentology research

### Scope

**In Scope:**
1. Four carbonate grain types: Peloids, Ooids, Intraclasts, Broken ooids
2. Thin-section microscopy images from carbonate formations
3. Two-stage pipeline: SAM-based segmentation + ML classification
4. Geological feature engineering (65 features including shape, texture, color, and domain-specific descriptors)
5. Handling extreme class imbalance through advanced loss functions and sampling strategies
6. Evaluation on held-out test set with balanced accuracy metrics

**Out of Scope:**
- Other facies types (e.g., fossils, cement types, matrix)
- Non-carbonate sedimentary rocks
- Real-time video stream analysis
- 3D microCT image analysis

---

## MATERIALS, METHODS, AND RESEARCH OPPORTUNITIES

### Materials

**Dataset:**
- 18 thin-section microscopy images of carbonate rocks
- ~2,674 manually annotated grain instances using LabelMe
- Images from diverse geological formations (various depositional environments)
- Current split: 9 images (training/validation), 9 images (held-out test set)
- Class distribution: Peloid (83%), Ooid (8%), Intraclast (7%), Broken ooid (2%)

**Software and Tools:**
- Python 3.9+ with scientific computing stack (NumPy, pandas, scikit-learn)
- XGBoost for gradient boosting classification
- OpenCV and scikit-image for image processing
- Segment Anything Model (SAM) for grain segmentation
- PyTorch for deep learning components

**Hardware:**
- GPU-enabled workstation (CUDA-capable) for SAM inference
- Standard computational resources for feature extraction and XGBoost training

### Methods

**Phase 1: Data Preparation and Augmentation**
1. Convert manual annotations to COCO format
2. Implement geological-aware data augmentation:
   - Rotation (0-360°) - grains are orientation-invariant
   - Scale variation (±20%) - different magnifications
   - Color jitter - varying staining/lighting conditions
   - Elastic deformation - natural grain shape variations
3. Create stratified train/validation/test splits preventing image leakage
4. Target: 10-20x augmentation to address small dataset size

**Phase 2: Segmentation with SAM**
1. Apply pre-trained SAM model for automatic grain detection
2. Compare SAM masks with manual annotations (IoU, precision, recall)
3. Develop post-processing pipeline to refine segmentation boundaries
4. Extract SAM's learned features as potential classifier inputs

**Phase 3: Feature Engineering**
1. **Hand-crafted features (65 total):**
   - Shape: area, perimeter, eccentricity, solidity, circularity
   - Texture: Local Binary Patterns (LBP), Gabor filters
   - Color: RGB histograms, mean/std per channel
   - Geological: roundness, sphericity, boundary completeness, internal homogeneity
   
2. **Deep learning features:**
   - SAM encoder embeddings
   - Pre-trained CNN features (ResNet, EfficientNet)

**Phase 4: Classification Models**
1. **Baseline models:**
   - XGBoost with balanced undersampling
   - Random Forest with class weights
   
2. **Advanced approaches:**
   - Focal Loss XGBoost (addresses extreme imbalance)
   - Cost-sensitive learning with inverse frequency weighting
   - Ensemble methods with diverse base learners
   
3. **Model regularization strategies:**
   - Strong regularization (high min_child_weight, low max_depth)
   - Feature selection (reduce from 65 to top 20-30)
   - Cross-validation with small sample correction

**Phase 5: Evaluation and Validation**
1. Metrics: Balanced accuracy, per-class precision/recall, F1-score
2. True held-out test set evaluation (9 unseen images)
3. Cross-validation analysis to detect overfitting
4. Confusion matrix analysis for error patterns
5. Compare CV performance vs. test performance (generalization gap)

**Phase 6: Pipeline Integration**
1. End-to-end system: Raw image → SAM segmentation → Feature extraction → Classification → Results
2. Visualization tools for grain detection and classification results
3. Performance benchmarking and optimization

### Research Opportunities

**1. Addressing Small Dataset Challenges:**
- Investigate optimal augmentation strategies for geological images
- Compare transfer learning vs. training from scratch
- Explore few-shot learning techniques for rare classes (Broken ooids)
- Meta-learning approaches for cross-domain adaptation

**2. Handling Extreme Class Imbalance:**
- Novel loss functions beyond focal loss
- Dynamic class reweighting during training
- Synthetic minority oversampling techniques (SMOTE) for geological data
- Hierarchical classification strategies

**3. SAM Integration Innovations:**
- Fine-tuning SAM on geological thin sections
- Prompt engineering for grain-specific segmentation
- Combining SAM masks with geological priors
- Multi-scale SAM application for different grain sizes

**4. Geological Domain Adaptation:**
- Define new geological features based on sedimentology principles
- Incorporate diagenetic alteration indices
- Model grain sorting and packing patterns
- Context-aware classification using neighboring grain relationships

**5. Generalization Studies:**
- Test system on different carbonate formations
- Cross-laboratory validation (different microscopes/staining)
- Temporal validation (samples from different geological ages)
- Transfer to related tasks (siliciclastic grain classification)

**6. Explainability and Trust:**
- Feature importance analysis for geological interpretation
- Visualize decision boundaries in feature space
- Uncertainty quantification for predictions
- Generate confidence scores for quality control

### Expected Contributions

**Scientific:**
- First comprehensive study integrating SAM with geological classification
- Novel dataset of annotated carbonate thin sections
- Quantitative analysis of classifier performance under extreme imbalance
- Best practices for ML in small-sample geological domains

**Technical:**
- Open-source automated microfacies classification system
- Geological-aware data augmentation pipeline
- Comparative study of classical vs. deep learning features
- Reproducible benchmark for future research

**Practical:**
- Tool for rapid reservoir characterization
- Reduction in manual analysis time (estimated 80-90%)
- Standardized classification methodology
- Educational resource for geological community

### Timeline (Estimated 12-18 months)

- **Months 1-3:** Literature review, data preparation, augmentation implementation
- **Months 4-6:** SAM integration, segmentation evaluation, feature engineering
- **Months 7-9:** Classification model development, hyperparameter optimization
- **Months 10-12:** System integration, comprehensive evaluation, validation studies
- **Months 13-15:** Cross-domain testing, generalization experiments
- **Months 16-18:** Thesis writing, paper preparation, system documentation

### Success Criteria

- Achieve >75% balanced accuracy on held-out test set
- <10% generalization gap between CV and test performance
- Demonstrate SAM segmentation IoU >0.8 vs. manual annotations
- Complete end-to-end pipeline from raw image to classified output
- System processes one thin section (<500 grains) in <5 minutes
- Publication-ready manuscript and open-source codebase

---

## Risk Mitigation

**Risk:** Small dataset limits model performance
**Mitigation:** Aggressive data augmentation, transfer learning, collect additional samples

**Risk:** SAM may not segment geological grains accurately
**Mitigation:** Fine-tuning, prompt engineering, fallback to classical segmentation methods

**Risk:** Extreme class imbalance prevents minority class learning
**Mitigation:** Multiple techniques (focal loss, SMOTE, ensemble methods), consider class merging

**Risk:** Poor generalization to new geological formations
**Mitigation:** Diverse training data, regularization, cross-domain validation

---

This thesis will advance both computer vision applications in geosciences and our understanding of how modern AI techniques can be adapted for specialized scientific domains with limited training data.
