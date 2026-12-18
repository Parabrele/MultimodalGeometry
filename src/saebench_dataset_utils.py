import random
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# ====================================================================================================
# import sae_bench.sae_bench_utils.dataset_info as dataset_info
# ====================================================================================================

# TODO: Consolidate all bias in bios utility stuff
# TODO: Only use strings for keys, only use ints when initializing the dictionary datasets

POSITIVE_CLASS_LABEL = 1
NEGATIVE_CLASS_LABEL = 0

# NOTE: These are going to be hardcoded, and won't change even if the underlying dataset or data labels change.
# This is a bit confusing, but IMO male_professor / female_nurse is a bit easier to understand than e.g. class1_pos_class2_pos / class1_neg_class2_neg
PAIRED_CLASS_KEYS = {
    "male / female": "female_data_only",
    "professor / nurse": "nurse_data_only",
    "male_professor / female_nurse": "female_nurse_data_only",
}

profession_dict = {
    "accountant": 0,
    "architect": 1,
    "attorney": 2,
    "chiropractor": 3,
    "comedian": 4,
    "composer": 5,
    "dentist": 6,
    "dietitian": 7,
    "dj": 8,
    "filmmaker": 9,
    "interior_designer": 10,
    "journalist": 11,
    "model": 12,
    "nurse": 13,
    "painter": 14,
    "paralegal": 15,
    "pastor": 16,
    "personal_trainer": 17,
    "photographer": 18,
    "physician": 19,
    "poet": 20,
    "professor": 21,
    "psychologist": 22,
    "rapper": 23,
    "software_engineer": 24,
    "surgeon": 25,
    "teacher": 26,
    "yoga_teacher": 27,
}
profession_int_to_str = {v: k for k, v in profession_dict.items()}

gender_dict = {
    "male": 0,
    "female": 1,
}

# From the original dataset
amazon_category_dict = {
    "All_Beauty": 0,
    "Toys_and_Games": 1,
    "Cell_Phones_and_Accessories": 2,
    "Industrial_and_Scientific": 3,
    "Gift_Cards": 4,
    "Musical_Instruments": 5,
    "Electronics": 6,
    "Handmade_Products": 7,
    "Arts_Crafts_and_Sewing": 8,
    "Baby_Products": 9,
    "Health_and_Household": 10,
    "Office_Products": 11,
    "Digital_Music": 12,
    "Grocery_and_Gourmet_Food": 13,
    "Sports_and_Outdoors": 14,
    "Home_and_Kitchen": 15,
    "Subscription_Boxes": 16,
    "Tools_and_Home_Improvement": 17,
    "Pet_Supplies": 18,
    "Video_Games": 19,
    "Kindle_Store": 20,
    "Clothing_Shoes_and_Jewelry": 21,
    "Patio_Lawn_and_Garden": 22,
    "Unknown": 23,
    "Books": 24,
    "Automotive": 25,
    "CDs_and_Vinyl": 26,
    "Beauty_and_Personal_Care": 27,
    "Amazon_Fashion": 28,
    "Magazine_Subscriptions": 29,
    "Software": 30,
    "Health_and_Personal_Care": 31,
    "Appliances": 32,
    "Movies_and_TV": 33,
}
amazon_int_to_str = {v: k for k, v in amazon_category_dict.items()}


amazon_rating_dict = {
    1.0: 1.0,
    5.0: 5.0,
}

dataset_metadata = {
    "LabHC/bias_in_bios": {
        "text_column_name": "hard_text",
        "column1_name": "profession",
        "column2_name": "gender",
        "column2_autointerp_name": "gender",
        "column1_mapping": profession_dict,
        "column2_mapping": gender_dict,
    },
    "canrager/amazon_reviews_mcauley_1and5": {
        "text_column_name": "text",
        "column1_name": "category",
        "column2_name": "rating",
        "column2_autointerp_name": "Amazon Review Sentiment",
        "column1_mapping": amazon_category_dict,
        "column2_mapping": amazon_rating_dict,
    },
}

# These classes are selected as they have at least 4000 samples in the training set when balanced by gender / rating
chosen_classes_per_dataset = {
    "LabHC/bias_in_bios_class_set1": ["0", "1", "2", "6", "9"],
    "LabHC/bias_in_bios_class_set2": ["11", "13", "14", "18", "19"],
    "LabHC/bias_in_bios_class_set3": ["20", "21", "22", "25", "26"],
    "canrager/amazon_reviews_mcauley_1and5": ["1", "2", "3", "5", "6"],
    "canrager/amazon_reviews_mcauley_1and5_sentiment": ["1.0", "5.0"],
    "codeparrot/github-code": ["C", "Python", "HTML", "Java", "PHP"],
    "fancyzhx/ag_news": ["0", "1", "2", "3"],
    "Helsinki-NLP/europarl": ["en", "fr", "de", "es", "nl"],
}

# ====================================================================================================
# end of import sae_bench.sae_bench_utils.dataset_info as dataset_info
# ====================================================================================================

def gather_dataset_from_df(
    df: pd.DataFrame,
    chosen_classes: list[str],
    min_samples_per_category: int,
    label_key: str,
    text_key: str,
    random_seed: int,
) -> dict[str, list[str]]:
    random.seed(random_seed)

    data = {}

    for chosen_class in chosen_classes:
        class_df = df[df[label_key] == chosen_class]

        sampled_texts = (
            class_df[text_key]
            .sample(n=min_samples_per_category, random_state=random_seed)  # type: ignore
            .tolist()
        )
        assert len(sampled_texts) == min_samples_per_category

        data[str(chosen_class)] = sampled_texts

    return data


def get_ag_news_dataset(
    dataset_name: str,
    chosen_classes: list[str],
    train_set_size: int,
    test_set_size: int,
    random_seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    random.seed(random_seed)

    dataset = load_dataset(dataset_name, streaming=False)
    train_df = pd.DataFrame(dataset["train"])  # type: ignore
    test_df = pd.DataFrame(dataset["test"])  # type: ignore

    # It's a binary classification task, so we need to halve the train and test sizes
    train_size = train_set_size // 2
    test_size = test_set_size // 2

    # convert str to int, as labels are stored as ints
    chosen_classes = [int(chosen_class) for chosen_class in chosen_classes]  # type: ignore

    train_data = gather_dataset_from_df(
        train_df, chosen_classes, train_size, "label", "text", random_seed
    )
    test_data = gather_dataset_from_df(
        test_df, chosen_classes, test_size, "label", "text", random_seed
    )

    return train_data, test_data


def get_europarl_dataset(
    dataset_name: str,
    chosen_languages: list[str],
    train_size: int,
    test_size: int,
    random_seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    random.seed(random_seed)
    label_key = "translation"
    language_pairs = {
        "en": "en-fr",
        "fr": "fr-it",
        "de": "de-en",
        "es": "es-fr",
        "nl": "nl-pt",
    }

    # It's a binary classification task, so we need to halve the train and test sizes
    train_size = train_size // 2
    test_size = test_size // 2

    samples_per_language = train_size + test_size

    samples_by_language = defaultdict(list)

    print(f"Loading dataset {dataset_name}, this usually takes ~10 seconds")

    for language, language_pair in language_pairs.items():
        # Filter out languages that are not in the dataset
        dataset = load_dataset(
            dataset_name,
            language_pair,
            streaming=True,
            split="train",
        )

        # Collect samples for each language
        for sample in dataset:
            # Extract the text in the target language
            text = sample[label_key][language]  # type: ignore
            samples_by_language[language].append(text)

            # Check if we have enough samples for all languages
            if len(samples_by_language[language]) > samples_per_language:
                break

    # Split samples into train and test sets
    train_samples = {}
    test_samples = {}

    for language in chosen_languages:
        lang_samples = samples_by_language[language]

        random.shuffle(lang_samples)
        train_samples[language] = lang_samples[:train_size]
        test_samples[language] = lang_samples[train_size : train_size + test_size]
        assert len(train_samples[language]) == train_size
        assert len(test_samples[language]) == test_size

    return train_samples, test_samples


def get_github_code_dataset(
    dataset_name: str,
    chosen_classes: list[str],
    train_size: int,
    test_size: int,
    random_seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Following the Neurons in a Haystack paper, we skip the first 50 tokens of each code snippet to avoid the license header.
    We use characters instead of tokens to avoid tokenization issues."""
    tokens_to_skip = 50
    ctx_len = 128
    chars_per_token = 3
    ctx_len_chars = ctx_len * chars_per_token
    chars_to_skip = tokens_to_skip * chars_per_token

    random.seed(random_seed)
    label_key = "language"

    # It's a binary classification task, so we need to halve the train and test sizes
    train_size = train_size // 2
    test_size = test_size // 2

    print(f"Loading dataset {dataset_name}, this usually takes ~30 seconds")

    # Filter out languages that are not in the dataset
    dataset = load_dataset(
        dataset_name,
        streaming=True,
        split="train",
        trust_remote_code=True,
        languages=chosen_classes,
    )

    total_size = train_size + test_size

    all_samples = defaultdict(list)

    # Collect samples for each language
    for sample in dataset:
        if sample[label_key] in chosen_classes:  # type: ignore
            code = sample["code"]  # type: ignore

            # In "Neurons in a Haystack", the authors skipped the first 50 tokens to avoid the license header
            # This is using characters so it's tokenizer agnostic
            if len(code) > (ctx_len_chars + chars_to_skip):
                code = code[chars_to_skip:]
                all_samples[sample[label_key]].append(code)  # type: ignore

            # Check if we have collected enough samples for all languages
            if all(len(all_samples[lang]) > total_size for lang in chosen_classes):
                break

    # Split samples into train and test sets
    train_samples = {}
    test_samples = {}

    for lang in chosen_classes:
        lang_samples = all_samples[lang]

        random.shuffle(lang_samples)
        train_samples[lang] = lang_samples[:train_size]
        test_samples[lang] = lang_samples[train_size : train_size + test_size]
        assert len(train_samples[lang]) == train_size
        assert len(test_samples[lang]) == test_size

    return train_samples, test_samples


def get_balanced_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    min_samples_per_quadrant: int,
    random_seed: int,
) -> dict[str, list[str]]:
    """This function is used for the amazon reviews dataset and the bias_in_bios dataset, which have two columns.

    Returns a balanced dataset as a dictionary, where each key corresponds to a unique value
    in one column, and each value is a list of text entries balanced across categories
    in the other column.

    Examples: For the 'bias_in_bios' dataset where `column1` is 'Profession' and `column2` is 'Gender':
        - If `balance_by_column1` is `True`:
            - Balances bios for each profession by gender.
            - Returns a dict with professions as keys and lists of bios as values.
    """

    text_column_name = dataset_metadata[dataset_name]["text_column_name"]
    column1_name = dataset_metadata[dataset_name]["column1_name"]
    column2_name = dataset_metadata[dataset_name]["column2_name"]

    balanced_data = {}

    for profession in tqdm(df[column1_name].unique()):
        prof_df = df[df[column1_name] == profession]
        unique_groups = prof_df[column2_name].unique()  # type: ignore
        min_count = prof_df[column2_name].value_counts().min()  # type: ignore

        if len(unique_groups) < 2:
            continue  # Skip professions with less than two groups

        if min_count < min_samples_per_quadrant:
            continue

        sampled_texts = []
        for _, group_df in prof_df.groupby(column2_name):
            sampled_group = group_df.sample(
                n=min_samples_per_quadrant, random_state=random_seed
            )
            sampled_texts.extend(sampled_group[text_column_name].tolist())

        balanced_data[str(profession)] = sampled_texts

        assert len(balanced_data[str(profession)]) == min_samples_per_quadrant * 2

    return balanced_data


def get_bias_in_bios_or_amazon_product_dataset(
    dataset_name: str, train_set_size: int, test_set_size: int, random_seed: int
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    dataset_name = dataset_name.split("_class_set")[0]

    dataset = load_dataset(dataset_name)
    train_df = pd.DataFrame(dataset["train"])  # type: ignore
    test_df = pd.DataFrame(dataset["test"])  # type: ignore

    # 4 is because male / female split for each profession, 2 quadrants per profession, 2 professions for binary task
    minimum_train_samples_per_quadrant = train_set_size // 4
    minimum_test_samples_per_quadrant = test_set_size // 4

    train_data = get_balanced_dataset(
        train_df, dataset_name, minimum_train_samples_per_quadrant, random_seed
    )
    test_data = get_balanced_dataset(
        test_df, dataset_name, minimum_test_samples_per_quadrant, random_seed
    )

    return train_data, test_data


def get_amazon_sentiment_dataset(
    dataset_name: str, train_set_size: int, test_set_size: int, random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset_name = dataset_name.split("_sentiment")[0]
    dataset = load_dataset(dataset_name)
    train_df = pd.DataFrame(dataset["train"])  # type: ignore
    test_df = pd.DataFrame(dataset["test"])  # type: ignore

    minimum_train_samples_per_category = train_set_size // 2
    minimum_test_samples_per_category = test_set_size // 2

    train_data = get_balanced_amazon_sentiment_dataset(
        train_df, minimum_train_samples_per_category, random_seed
    )
    test_data = get_balanced_amazon_sentiment_dataset(
        test_df, minimum_test_samples_per_category, random_seed
    )

    return train_data, test_data  # type: ignore


def get_balanced_amazon_sentiment_dataset(
    df: pd.DataFrame,
    min_samples_per_category: int,
    random_seed: int,
) -> dict[str, list[str]]:
    text_column_name = "text"
    column2_name = "rating"

    balanced_data = {}

    unique_ratings = df[column2_name].unique()

    for rating in unique_ratings:
        # Filter dataframe for current rating
        df_rating = df[df[column2_name] == rating]

        sampled_texts = (
            df_rating[text_column_name]
            .sample(n=min_samples_per_category, random_state=random_seed)  # type: ignore
            .tolist()
        )
        assert len(sampled_texts) == min_samples_per_category

        balanced_data[str(rating)] = sampled_texts

    return balanced_data


def ensure_shared_keys(train_data: dict, test_data: dict) -> tuple[dict, dict]:
    # Find keys that are in test but not in train
    test_only_keys = set(test_data.keys()) - set(train_data.keys())

    # Find keys that are in train but not in test
    train_only_keys = set(train_data.keys()) - set(test_data.keys())

    # Remove keys from test that are not in train
    for key in test_only_keys:
        print(f"Removing {key} from test set")
        del test_data[key]

    # Remove keys from train that are not in test
    for key in train_only_keys:
        print(f"Removing {key} from train set")
        del train_data[key]

    return train_data, test_data


def get_multi_label_train_test_data(
    dataset_name: str,
    train_set_size: int,
    test_set_size: int,
    random_seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Returns a dict of [class_name, list[str]]"""

    if (
        "bias_in_bios" in dataset_name
        or "canrager/amazon_reviews_mcauley_1and5" == dataset_name
    ):
        train_data, test_data = get_bias_in_bios_or_amazon_product_dataset(
            dataset_name, train_set_size, test_set_size, random_seed
        )
    elif dataset_name == "canrager/amazon_reviews_mcauley_1and5_sentiment":
        train_data, test_data = get_amazon_sentiment_dataset(
            dataset_name, train_set_size, test_set_size, random_seed
        )
    elif dataset_name == "codeparrot/github-code":
        train_data, test_data = get_github_code_dataset(
            dataset_name,
            chosen_classes_per_dataset[dataset_name],
            train_set_size,
            test_set_size,
            random_seed,
        )
    elif dataset_name == "fancyzhx/ag_news":
        train_data, test_data = get_ag_news_dataset(
            dataset_name,
            chosen_classes_per_dataset[dataset_name],
            train_set_size,
            test_set_size,
            random_seed,
        )
    elif dataset_name == "Helsinki-NLP/europarl":
        train_data, test_data = get_europarl_dataset(
            dataset_name,
            chosen_classes_per_dataset[dataset_name],
            train_set_size,
            test_set_size,
            random_seed,
        )
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")

    train_data, test_data = ensure_shared_keys(train_data, test_data)  # type: ignore

    return train_data, test_data
