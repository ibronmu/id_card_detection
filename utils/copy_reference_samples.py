import shutil
import os

# Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref_dir = os.path.join(base_dir, 'reference_images')
raw_dir = os.path.join(base_dir, 'data', 'raw')

# Source images
original_src = os.path.join(ref_dir, 'original_id.jpeg')
fake_src = os.path.join(ref_dir, 'fake_imge.jpeg')

# Destination files
original_dest1 = os.path.join(raw_dir, 'original', 'sample1.jpg')
original_dest2 = os.path.join(raw_dir, 'original', 'sample2.jpg')
fake_dest1 = os.path.join(raw_dir, 'fake', 'sample1.jpg')
fake_dest2 = os.path.join(raw_dir, 'fake', 'sample2.jpg')

# Copy files
def copy_samples():
    shutil.copyfile(original_src, original_dest1)
    shutil.copyfile(original_src, original_dest2)
    shutil.copyfile(fake_src, fake_dest1)
    shutil.copyfile(fake_src, fake_dest2)
    print('✅ Reference images copied to raw/original and raw/fake as samples.')

if __name__ == "__main__":
    copy_samples()
