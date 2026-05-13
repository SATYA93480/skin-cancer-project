from src.data.load_data import load_metadata

def main():
    df = load_metadata()
    print("\nData loaded successfully!")

if __name__ == "__main__":
    main()