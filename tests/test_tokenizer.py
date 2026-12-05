from pathlib import Path

from tinygpt.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent
CORPUS = (ROOT / "data" / "corpus_zh.txt").read_text(encoding="utf-8")


def test_build_and_roundtrip():
    tokenizer = CharTokenizer.build("你好世界，hello！")
    assert tokenizer.vocab_size == len(set("你好世界，hello！"))
    ids = tokenizer.encode("世界")
    assert tokenizer.decode(ids) == "世界"


def test_encode_drops_unknown_by_default():
    tokenizer = CharTokenizer.build("你好")
    assert tokenizer.encode("你好z") == tokenizer.encode("你好")
    with __import__("pytest").raises(ValueError):
        tokenizer.encode("你好z", drop_unknown=False)


def test_save_load(tmp_path):
    tokenizer = CharTokenizer.build(CORPUS[:2000])
    path = tmp_path / "tk.json"
    tokenizer.save(path)
    loaded = CharTokenizer.load(path)
    ids = tokenizer.encode(CORPUS[100:300])
    assert loaded.decode(ids) == CORPUS[100:300]
    assert loaded.vocab_size == tokenizer.vocab_size


def test_real_corpus_coverage():
    """真实语料上编解码必须无损。"""
    tokenizer = CharTokenizer.build(CORPUS)
    assert tokenizer.decode(tokenizer.encode(CORPUS)) == CORPUS
