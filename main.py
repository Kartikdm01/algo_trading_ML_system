from src.data.fetch_data import fetch_all_stocks
from src.data.clean_data import clean_market_data
from src.features.build_features import build_features
from src.labels.create_labels import create_labels
from src.models.train_model1 import train_model1


def main():
    fetch_all_stocks()
    clean_market_data()
    build_features()
    create_labels()
    train_model1()


if __name__ == "__main__":
    main()