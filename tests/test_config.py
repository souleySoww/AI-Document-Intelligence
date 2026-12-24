from docintel import config


def test_corpus_size_meets_requirement():
    assert len(config.CATEGORIES) * config.PDFS_PER_CATEGORY >= 50


def test_data_directory_is_inside_project():
    assert config.DATA_DIR.parent == config.PROJECT_ROOT