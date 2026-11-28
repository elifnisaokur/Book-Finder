from bookfinder.pipeline.matching import levenshtein, match_score, normalize, similarity


def test_levenshtein_classic():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_normalize_turkish():
    assert normalize("Çalıkuşu — Reşat NURİ!") == "calikusu resat nuri"
    assert normalize("İnce Memed") == "ince memed"


def test_ocr_noise_still_matches():
    # typical OCR errors: v<->y, rn<->m, extra author text
    assert match_score("Madame Bovary", "Madame Bovarv Flaubert")["score"] > 0.85
    assert match_score("Moby Dick", "HERMAN MELVILLE MOBY DlCK")["score"] > 0.8


def test_unrelated_titles_score_low():
    assert match_score("Moby Dick", "Pride and Prejudice Jane Austen")["score"] < 0.5
    assert similarity("abc", "xyz") == 0.0
