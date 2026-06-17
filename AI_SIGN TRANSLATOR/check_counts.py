import os

def count_files_in_directory(path):
    """Counts the number of files in a given directory."""
    if not os.path.exists(path):
        return 0
    # Use os.listdir and check if the path is a file, preventing folder count errors
    return len([name for name in os.listdir(path) if os.path.isfile(os.path.join(path, name))])

# Note: The gesture ' water' must match the label in collect_images.py and gesture_labels.json
hello_count = count_files_in_directory('data/hello')
yes_count = count_files_in_directory('data/yes')
food_count = count_files_in_directory('data/food')
water_count = count_files_in_directory('data/ water')

print(f"File count in data/hello: {hello_count}")
print(f"File count in data/yes: {yes_count}")
print(f"File count in data/food: {food_count}")
print(f"File count in data/ water: {water_count}")
