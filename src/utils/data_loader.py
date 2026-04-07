"""
Enhanced Data loader for CIC-DDoS2019 dataset with automatic absolute path detection
"""
import pandas as pd
from pathlib import Path
from loguru import logger

class DDoSDataLoader:
    """Load and combine CIC-DDoS2019 dataset files from date-organized folders"""

    def __init__(self, data_dir='data/raw'):
        # Automatically resolve absolute path relative to script location
        script_dir = Path(__file__).parent.resolve()
        self.data_dir = (script_dir / data_dir).resolve()
        self.available_files = {}
        self.scan_available_files()

    def scan_available_files(self):
        """Recursively scan all subfolders and catalog all CSV files"""
        logger.info(f"Scanning dataset folders recursively in {self.data_dir} ...")
        self.available_files = {}

        # Walk through all subdirectories
        for folder_path in self.data_dir.rglob('*'):
            if folder_path.is_dir():
                csv_files = list(folder_path.glob('*.csv'))
                if csv_files:
                    folder_name = folder_path.relative_to(self.data_dir).as_posix()
                    self.available_files[folder_name] = []
                    for csv_file in csv_files:
                        file_size = csv_file.stat().st_size / (1024**2)  # MB
                        self.available_files[folder_name].append({
                            'name': csv_file.name,
                            'path': csv_file,
                            'size_mb': file_size
                        })

        if not self.available_files:
            logger.warning(f"No CSV files found in {self.data_dir.resolve()}")
        return self.available_files

    def list_all_files(self):
        """Display all available files organized by folder"""
        print("\n" + "="*70)
        print("CIC-DDoS2019 Dataset Structure")
        print("="*70)

        for folder, files in self.available_files.items():
            print(f"\n📁 Folder: {folder}/")
            print(f"   Files found: {len(files)}")
            print("   " + "-"*66)

            for file_info in sorted(files, key=lambda x: x['name']):
                print(f"   {file_info['name']:<40} {file_info['size_mb']:>8.2f} MB")

        total_files = sum(len(files) for files in self.available_files.values())
        print("\n" + "="*70)
        print(f"Total CSV files: {total_files}")
        print("="*70)

    def identify_attack_types(self):
        """Identify which files correspond to which attack types"""
        attack_mapping = {
            'TCP_SYN': [],
            'UDP': [],
            'DNS': [],
            'LDAP': [],
            'MSSQL': [],
            'NetBIOS': [],
            'NTP': [],
            'SNMP': [],
            'SSDP': [],
            'TFTP': [],
            'BENIGN': []
        }

        for folder, files in self.available_files.items():
            for file_info in files:
                filename = file_info['name'].lower()
                if 'syn' in filename:
                    attack_mapping['TCP_SYN'].append(file_info['path'])
                elif 'udp' in filename and 'dns' not in filename:
                    attack_mapping['UDP'].append(file_info['path'])
                elif 'dns' in filename:
                    attack_mapping['DNS'].append(file_info['path'])
                elif 'ldap' in filename:
                    attack_mapping['LDAP'].append(file_info['path'])
                elif 'mssql' in filename:
                    attack_mapping['MSSQL'].append(file_info['path'])
                elif 'netbios' in filename:
                    attack_mapping['NetBIOS'].append(file_info['path'])
                elif 'ntp' in filename:
                    attack_mapping['NTP'].append(file_info['path'])
                elif 'snmp' in filename:
                    attack_mapping['SNMP'].append(file_info['path'])
                elif 'ssdp' in filename:
                    attack_mapping['SSDP'].append(file_info['path'])
                elif 'tftp' in filename:
                    attack_mapping['TFTP'].append(file_info['path'])
                elif 'benign' in filename:
                    attack_mapping['BENIGN'].append(file_info['path'])

        return attack_mapping

    def display_attack_mapping(self):
        """Show which files map to which attack types"""
        attack_mapping = self.identify_attack_types()

        print("\n" + "="*70)
        print("Attack Type Mapping")
        print("="*70)

        for attack_type, files in attack_mapping.items():
            if files:
                print(f"\n🎯 {attack_type}:")
                for filepath in files:
                    print(f"   ✓ {filepath.parent.name}/{filepath.name}")

        print("\n" + "="*70)
        return attack_mapping

    def create_three_class_config(self):
        """Suggest best file configuration for 3-class classification"""
        attack_mapping = self.identify_attack_types()
        config = {
            'TCP_SYN': attack_mapping['TCP_SYN'],
            'UDP': attack_mapping['UDP'],
            'APPLICATION': (
                attack_mapping['DNS'] +
                attack_mapping['NTP'] +
                attack_mapping['LDAP']
            )
        }

        print("\n" + "="*70)
        print("Recommended 3-Class Configuration")
        print("="*70)

        for attack_type, files in config.items():
            print(f"\n📊 Class: {attack_type}")
            print(f"   Files: {len(files)}")
            for filepath in files:
                print(f"   → {filepath.parent.name}/{filepath.name}")

        return config

    def load_file(self, filepath, attack_type, nrows=None):
        """Load a single CSV file"""
        logger.info(f"Loading {filepath.parent.name}/{filepath.name}...")
        try:
            df = pd.read_csv(filepath, nrows=nrows)
            df['attack_type'] = attack_type
            df['source_file'] = filepath.name
            logger.info(f"  Loaded {len(df):,} records")
            return df
        except Exception as e:
            logger.error(f"  Error loading {filepath.name}: {e}")
            return None

    def load_three_class_dataset(self, nrows_per_file=None, balance=True):
        """Load dataset for 3-class classification"""
        config = self.create_three_class_config()

        print("\n" + "="*70)
        print("Loading Three-Class Dataset")
        print("="*70)

        dfs = []
        class_sizes = {}

        for attack_type, filepaths in config.items():
            if not filepaths:
                logger.warning(f"No files found for {attack_type}")
                continue

            class_dfs = []
            for filepath in filepaths:
                df = self.load_file(filepath, attack_type, nrows=nrows_per_file)
                if df is not None:
                    class_dfs.append(df)

            if class_dfs:
                combined = pd.concat(class_dfs, ignore_index=True)
                class_sizes[attack_type] = len(combined)
                dfs.append(combined)
                print(f"✓ {attack_type}: {len(combined):,} samples")

        if not dfs:
            raise ValueError("No data loaded! Check file paths.")

        full_dataset = pd.concat(dfs, ignore_index=True)

        print(f"\n📊 Total samples before balancing: {len(full_dataset):,}")
        print("\nClass distribution:")
        print(full_dataset['attack_type'].value_counts())

        if balance:
            min_size = min(class_sizes.values())
            print(f"\n⚖️  Balancing to {min_size:,} samples per class...")
            balanced_dfs = []
            for attack_type in config.keys():
                class_df = full_dataset[full_dataset['attack_type'] == attack_type]
                if len(class_df) > min_size:
                    class_df = class_df.sample(n=min_size, random_state=42)
                balanced_dfs.append(class_df)
            full_dataset = pd.concat(balanced_dfs, ignore_index=True)
            print(f"\n✓ Balanced dataset: {len(full_dataset):,} samples")
            print("\nBalanced distribution:")
            print(full_dataset['attack_type'].value_counts())

        full_dataset = full_dataset.sample(frac=1, random_state=42).reset_index(drop=True)

        print("\n" + "="*70)
        print(f"✅ Dataset loaded successfully!")
        print(f"   Shape: {full_dataset.shape}")
        print(f"   Classes: {full_dataset['attack_type'].nunique()}")
        print(f"   Memory: {full_dataset.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print("="*70)

        return full_dataset


# ------------------ Main Execution ------------------
if __name__ == "__main__":
    import sys
    from loguru import logger

    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    logger.add("logs/data_loading.log", rotation="10 MB")

    Path("logs").mkdir(exist_ok=True)

    try:
        # Initialize loader — path is now resolved automatically
        loader = DDoSDataLoader(data_dir='../../data/raw')  # Adjust relative to script location if needed

        # Step 1: List all files
        loader.list_all_files()

        # Step 2: Show attack type mapping
        loader.display_attack_mapping()

        # Step 3: Load a small sample
        print("\n" + "="*70)
        print("Loading Sample Dataset (10,000 rows per file)")
        print("="*70)

        df = loader.load_three_class_dataset(nrows_per_file=10000, balance=True)

        # Step 4: Save sample
        output_path = Path('data/processed/sample_dataset.csv')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\n💾 Sample saved to: {output_path}")

        # Step 5: Show sample data
        print("\n" + "="*70)
        print("Sample Data Preview")
        print("="*70)
        print(df.head(10))

        print("\n" + "="*70)
        print("Feature Information")
        print("="*70)
        print(f"Total features: {len(df.columns) - 2}")  # Exclude attack_type and source_file
        print(f"Feature names (first 20):")
        feature_cols = [col for col in df.columns if col not in ['attack_type', 'source_file']]
        for i, col in enumerate(feature_cols[:20], 1):
            print(f"  {i:2d}. {col}")

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
