import wfdb
from pathlib import Path

def download_mitbih(data_dir='data/raw'):
    """
    Download complete MIT-BIH Arrhythmia Database
    
    Args:
        data_dir: Directory to save the data (default: 'data/raw')
    """
    # Create directory
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Downloading MIT-BIH Arrhythmia Database")
    print("="*60)
    print(f"Destination: {data_path.absolute()}")
    print("\nThis will download ~110 MB of data.")
    print("Please wait, this may take 5-10 minutes depending on your connection...\n")
    
    try:
        # Download entire database
        wfdb.dl_database('mitdb', str(data_path))
        
        print("\n" + "="*60)
        print("✓ Download complete!")
        print(f"✓ Data saved to: {data_path.absolute()}")
        print("="*60)
        
        # Verify download
        print("\nVerifying download...")
        files = list(data_path.glob('*'))
        print(f"Total files downloaded: {len(files)}")
        
        # Count .dat files (signal files)
        dat_files = list(data_path.glob('*.dat'))
        print(f"Signal files (.dat): {len(dat_files)}")
        print(f"Expected: 48 records")
        
        if len(dat_files) == 48:
            print("\n✓ All 48 records downloaded successfully!")
        else:
            print(f"\n⚠ Warning: Expected 48 records, found {len(dat_files)}")
        
    except Exception as e:
        print(f"\n✗ Error during download: {e}")
        print("Please check your internet connection and try again.")
        raise

if __name__ == "__main__":
    download_mitbih()