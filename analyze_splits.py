"""Analyze dataset distribution across train/val/test splits."""
import json
from pathlib import Path
from collections import defaultdict

# Load all COCO files
coco_dir = Path('data/processed/coco')

print('=' * 80)
print('DATASET DISTRIBUTION ANALYSIS')
print('=' * 80)

# Test set
test_data = json.load(open(coco_dir / 'test_set.json'))
print(f'\n📊 TEST SET:')
print(f'  Images: {len(test_data["images"])}')
print(f'  Instances: {len(test_data["annotations"])}')
print(f'  Images: {[img["file_name"] for img in test_data["images"]]}')

# Count per class
cats = {c['id']: c['name'] for c in test_data['categories']}
class_counts = {}
for ann in test_data['annotations']:
    class_name = cats[ann['category_id']]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1
print(f'  Class distribution:')
for cls in sorted(class_counts.keys()):
    print(f'    {cls}: {class_counts[cls]}')

# CV folds
print(f'\n📊 CROSS-VALIDATION FOLDS:')
cv_train_total = 0
cv_val_total = 0
all_train_images = set()
all_val_images = set()
all_cv_images = set()

for fold in range(1, 6):
    train_data = json.load(open(coco_dir / f'fold{fold}_train.json'))
    val_data = json.load(open(coco_dir / f'fold{fold}_val.json'))
    
    train_imgs = [img["file_name"] for img in train_data["images"]]
    val_imgs = [img["file_name"] for img in val_data["images"]]
    
    all_train_images.update(train_imgs)
    all_val_images.update(val_imgs)
    all_cv_images.update(train_imgs)
    all_cv_images.update(val_imgs)
    
    print(f'\n  Fold {fold}:')
    print(f'    Train: {len(train_data["images"])} images, {len(train_data["annotations"])} instances')
    print(f'    Val:   {len(val_data["images"])} images, {len(val_data["annotations"])} instances')
    print(f'    Ratio: {len(train_data["annotations"])}/{len(val_data["annotations"])} = {len(train_data["annotations"])/len(val_data["annotations"]):.1f}:1')
    print(f'    Train images: {train_imgs}')
    print(f'    Val images:   {val_imgs}')
    
    cv_train_total += len(train_data["annotations"])
    cv_val_total += len(val_data["annotations"])

print(f'\n  CV Summary:')
print(f'    Unique images in CV: {len(all_cv_images)}')
print(f'    Total train instances across folds: {cv_train_total}')
print(f'    Total val instances across folds: {cv_val_total}')
print(f'    Avg instances per fold: train={cv_train_total/5:.0f}, val={cv_val_total/5:.0f}')

# Total dataset
full_data = json.load(open(coco_dir / 'full_dataset.json'))
print(f'\n📊 FULL DATASET:')
print(f'  Total images: {len(full_data["images"])}')
print(f'  Total instances: {len(full_data["annotations"])}')
all_images = [img["file_name"] for img in full_data["images"]]
print(f'  All images: {sorted(all_images)}')

# Overall class distribution
cats_full = {c['id']: c['name'] for c in full_data['categories']}
class_counts_full = {}
for ann in full_data['annotations']:
    class_name = cats_full[ann['category_id']]
    class_counts_full[class_name] = class_counts_full.get(class_name, 0) + 1
print(f'\n  Class distribution across full dataset:')
total_instances = sum(class_counts_full.values())
for cls in sorted(class_counts_full.keys()):
    count = class_counts_full[cls]
    pct = 100 * count / total_instances
    print(f'    {cls}: {count} ({pct:.1f}%)')

# Check for data leakage
test_imgs = set([img["file_name"] for img in test_data["images"]])
print(f'\n🔍 DATA LEAKAGE CHECK:')
print(f'  Test images: {len(test_imgs)}')
print(f'  CV images: {len(all_cv_images)}')
print(f'  Total unique images: {len(test_imgs | all_cv_images)}')
overlap = test_imgs & all_cv_images
if overlap:
    print(f'  ❌ WARNING: {len(overlap)} images appear in both CV and test sets!')
    print(f'     Overlapping images: {overlap}')
else:
    print(f'  ✅ No overlap - test set properly isolated')

# Check CV consistency
print(f'\n🔍 CV FOLD CONSISTENCY:')
print(f'  Images appearing in train: {len(all_train_images)}')
print(f'  Images appearing in val: {len(all_val_images)}')
if all_train_images == all_val_images:
    print(f'  ✅ All CV images used in both train and val across folds (good k-fold)')
else:
    missing_from_val = all_train_images - all_val_images
    missing_from_train = all_val_images - all_train_images
    if missing_from_val:
        print(f'  ⚠️  Images only in train: {missing_from_val}')
    if missing_from_train:
        print(f'  ⚠️  Images only in val: {missing_from_train}')

print('\n' + '=' * 80)
print('SUMMARY')
print('=' * 80)
print(f'Total dataset: {len(full_data["images"])} images, {len(full_data["annotations"])} instances')
print(f'CV set: {len(all_cv_images)} images ({100*len(all_cv_images)/len(full_data["images"]):.1f}%)')
print(f'Test set: {len(test_imgs)} images ({100*len(test_imgs)/len(full_data["images"]):.1f}%)')
print(f'Test set instances: {len(test_data["annotations"])} ({100*len(test_data["annotations"])/len(full_data["annotations"]):.1f}%)')
print('=' * 80)
