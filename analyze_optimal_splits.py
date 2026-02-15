"""Analyze 11 images and recommend optimal train/val/test distribution."""
import json
from pathlib import Path
from collections import defaultdict

# Load full dataset
coco_dir = Path('data/processed/coco')
full_data = json.load(open(coco_dir / 'full_dataset.json'))

# Build image-to-annotations mapping
cats = {c['id']: c['name'] for c in full_data['categories']}
image_id_to_name = {img['id']: img['file_name'] for img in full_data['images']}

# Count instances per image per class
image_class_counts = defaultdict(lambda: defaultdict(int))
image_total_counts = defaultdict(int)

for ann in full_data['annotations']:
    img_name = image_id_to_name[ann['image_id']]
    class_name = cats[ann['category_id']]
    image_class_counts[img_name][class_name] += 1
    image_total_counts[img_name] += 1

print('=' * 100)
print('PER-IMAGE CLASS DISTRIBUTION ANALYSIS (11 IMAGES)')
print('=' * 100)

# Print detailed breakdown
all_classes = sorted(cats.values())
print(f"\n{'Image':<25} {'Total':<8}", end='')
for cls in all_classes:
    print(f"{cls:<15}", end='')
print()
print('-' * 100)

for img_name in sorted(image_class_counts.keys()):
    print(f"{img_name:<25} {image_total_counts[img_name]:<8}", end='')
    for cls in all_classes:
        count = image_class_counts[img_name].get(cls, 0)
        if count > 0:
            print(f"{count:<15}", end='')
        else:
            print(f"{'-':<15}", end='')
    print()

# Analyze rare classes
print('\n' + '=' * 100)
print('RARE CLASS ANALYSIS')
print('=' * 100)

rare_classes = ['Quartz grain', 'Bivalve', 'Ostracod']
for cls in rare_classes:
    print(f"\n{cls}:")
    images_with_class = [(img, count) for img, counts in image_class_counts.items() 
                         if cls in counts for count in [counts[cls]]]
    total = sum(count for _, count in images_with_class)
    print(f"  Total instances: {total}")
    print(f"  Images containing {cls}:")
    for img, count in sorted(images_with_class, key=lambda x: -x[1]):
        print(f"    {img}: {count} instances")

# Propose optimal split
print('\n' + '=' * 100)
print('RECOMMENDED OPTIMAL SPLIT')
print('=' * 100)

print("\n📋 Strategy:")
print("  1. Ensure rare classes appear in BOTH train and test")
print("  2. Keep test set ~20-25% (2-3 images)")
print("  3. Maximize training data while maintaining diversity")

# Identify critical images for rare classes
quartz_images = [(img, image_class_counts[img]['Quartz grain']) 
                 for img in image_class_counts if 'Quartz grain' in image_class_counts[img]]
bivalve_images = [(img, image_class_counts[img]['Bivalve']) 
                  for img in image_class_counts if 'Bivalve' in image_class_counts[img]]
ostracod_images = [(img, image_class_counts[img]['Ostracod']) 
                   for img in image_class_counts if 'Ostracod' in image_class_counts[img]]

print(f"\nImages with Quartz grain ({len(quartz_images)}):")
for img, count in sorted(quartz_images, key=lambda x: -x[1]):
    print(f"  {img}: {count}")

print(f"\nImages with Bivalve ({len(bivalve_images)}):")
for img, count in sorted(bivalve_images, key=lambda x: -x[1]):
    print(f"  {img}: {count}")

print(f"\nImages with Ostracod ({len(ostracod_images)}):")
for img, count in sorted(ostracod_images, key=lambda x: -x[1]):
    print(f"  {img}: {count}")

# Recommendation
print('\n' + '=' * 100)
print('PROPOSED OPTIMAL DISTRIBUTION')
print('=' * 100)

# Find image with most quartz grain
quartz_img = max(quartz_images, key=lambda x: x[1])[0] if quartz_images else None

# Find images with bivalve
bivalve_imgs = [img for img, _ in bivalve_images] if bivalve_images else []

# Find images with ostracod
ostracod_imgs = [img for img, _ in ostracod_images] if ostracod_images else []

print("\n🎯 OPTION 1: Maximum Coverage (Keep all 7 classes)")
print("\nTest Set (2 images, ~20%):")
# Try to get images with rare classes in test
test_candidates = []
remaining = list(image_class_counts.keys())

# Strategy: Move ONE image with quartz to training, keep one in test
# Move ONE image with bivalve to test
# Balance ostracod
if quartz_img:
    # Keep one quartz image in test
    test_candidates.append(quartz_img)
    remaining.remove(quartz_img)
    print(f"  - {quartz_img} (has Quartz grain)")
    
# Add one more diverse image
# Prefer one with bivalve or good ostracod representation
for img in bivalve_imgs:
    if img in remaining:
        test_candidates.append(img)
        remaining.remove(img)
        print(f"  - {img} (has Bivalve)")
        break

if len(test_candidates) < 2:
    # Add most representative image
    best_img = max(remaining, key=lambda x: image_total_counts[x])
    test_candidates.append(best_img)
    remaining.remove(best_img)
    print(f"  - {best_img} (most instances)")

test_instances = sum(image_total_counts[img] for img in test_candidates)
print(f"\n  Total test instances: {test_instances}")

print(f"\nTraining + CV Set ({len(remaining)} images, ~80%):")
train_instances = sum(image_total_counts[img] for img in remaining)
print(f"  Total train+CV instances: {train_instances}")
print(f"  Images: {sorted(remaining)}")

# Check if this solves the problem
print("\n✅ Coverage check:")
test_classes = set()
train_classes = set()
for img in test_candidates:
    test_classes.update(image_class_counts[img].keys())
for img in remaining:
    train_classes.update(image_class_counts[img].keys())

print(f"  Classes in test: {len(test_classes)} - {sorted(test_classes)}")
print(f"  Classes in train: {len(train_classes)} - {sorted(train_classes)}")
overlap = test_classes & train_classes
print(f"  Classes in BOTH: {len(overlap)} - {sorted(overlap)}")
missing_from_train = test_classes - train_classes
missing_from_test = train_classes - test_classes
if missing_from_train:
    print(f"  ❌ Missing from train: {missing_from_train}")
if missing_from_test:
    print(f"  ⚠️  Missing from test: {missing_from_test}")

# Alternative: Exclude rare classes
print('\n' + '=' * 100)
print("🎯 OPTION 2: Exclude Rare Classes (4 classes only)")
print('=' * 100)
print("\nExclude: Quartz grain (9), Bivalve (4), Ostracod (28)")
print("Keep: Peloid (2103), Ooid (195), Intraclast (94), Broken ooid (27)")

main_classes = ['Peloid', 'Ooid', 'Intraclast', 'Broken ooid']
total_main = sum(sum(image_class_counts[img].get(cls, 0) for cls in main_classes)
                 for img in image_class_counts.keys())
print(f"\nTotal instances with 4 classes: {total_main} (was 2460)")
print(f"Remaining: {total_main/2460*100:.1f}% of dataset")

print('\n' + '=' * 100)
