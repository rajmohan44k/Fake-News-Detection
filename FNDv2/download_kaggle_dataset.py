"""
download_kaggle_dataset.py — Download fake news datasets from Kaggle

Popular datasets:
1. "Fake and real news dataset" — CSV with 'text' and 'label' columns
2. "ISOT Fake News Dataset" — Separate CSV files for fake and real news
3. "WELFake Dataset" — High-quality 72K articles dataset

Setup:
    1. Install kaggle: pip install kaggle
    2. Get API key from https://www.kaggle.com/settings/account
    3. Place kaggle.json in C:\\Users\\<username>\\.kaggle\\
       (Windows automatically creates the folder)
    4. Run this script: python download_kaggle_dataset.py
"""

import os
import sys
import subprocess

def install_kaggle():
    """Install kaggle CLI if not already installed."""
    try:
        import kaggle
        print("✓ kaggle is already installed")
        return True
    except ImportError:
        print("Installing kaggle CLI...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])
        print("✓ kaggle installed successfully")
        return True

def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = os.path.expanduser("~/.kaggle")
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
    
    if not os.path.exists(kaggle_json):
        print("\n⚠️  Kaggle API credentials not found!")
        print("\nSetup instructions:")
        print("1. Go to https://www.kaggle.com/settings/account")
        print("2. Click 'Create New API Token'")
        print("3. This downloads kaggle.json")
        print(f"4. Place it in: {kaggle_dir}")
        print("\nThen run this script again.")
        return False
    
    # Check permissions (should be 600 on Linux/Mac)
    if sys.platform != "win32":
        os.chmod(kaggle_json, 0o600)
    
    print(f"✓ Kaggle credentials found: {kaggle_json}")
    return True

def download_isot_dataset():
    """Download ISOT Fake News Dataset (recommended for balanced data)."""
    print("\n" + "="*70)
    print("Downloading ISOT Fake News Dataset...")
    print("="*70)
    
    dataset_name = "clmentbisaillon/fake-and-real-news-dataset"
    output_dir = os.path.dirname(__file__)
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        print(f"Downloading to: {output_dir}")
        api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
        print("✓ Dataset downloaded successfully!")
        return True
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return False

def download_welfake_dataset():
    """Download WELFake Dataset (larger, higher quality)."""
    print("\n" + "="*70)
    print("Downloading WELFake Dataset (72K articles)...")
    print("="*70)
    
    dataset_name = "saurabhshahane/fake-news-classification"
    output_dir = os.path.dirname(__file__)
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        print(f"Downloading to: {output_dir}")
        api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
        print("✓ Dataset downloaded successfully!")
        return True
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return False

def main():
    print("\n" + "="*70)
    print("Kaggle Fake News Dataset Downloader")
    print("="*70)
    
    # Step 1: Install kaggle
    if not install_kaggle():
        return False
    
    # Step 2: Check credentials
    if not check_kaggle_credentials():
        return False
    
    # Step 3: Choose dataset
    print("\n" + "-"*70)
    print("Available datasets:")
    print("-"*70)
    print("1. ISOT Fake News Dataset (balanced, recommended)")
    print("2. WELFake Dataset (72K articles, high quality)")
    print("3. Exit")
    
    choice = input("\nSelect dataset to download (1-3): ").strip()
    
    if choice == "1":
        success = download_isot_dataset()
    elif choice == "2":
        success = download_welfake_dataset()
    else:
        print("Exiting...")
        return False
    
    if success:
        print("\n✓ Next steps:")
        print("  1. Check the downloaded CSV file structure")
        print("  2. Update train.py to use the new dataset")
        print("  3. Run: python train.py --csv <downloaded_file.csv> --text-col text --label-col label")
    
    return success

if __name__ == "__main__":
    main()
