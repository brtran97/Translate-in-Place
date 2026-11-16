"""CPU tests for the Manga109 loader, run against a small generated mock dataset."""

import numpy as np
import pytest

from src.data.manga109 import Manga109, keepout_mask, split_books
from src.data.mock_manga109 import generate

N_BOOKS, N_PAGES, W, H = 5, 3, 600, 420


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("manga109_mock")
    generate(root, n_books=N_BOOKS, n_pages=N_PAGES, seed=123, width=W, height=H)
    return root


@pytest.fixture(scope="module")
def ds(mock_root):
    return Manga109(mock_root)


def test_books_and_pages(ds):
    books = ds.books()
    assert len(books) == N_BOOKS
    for book in books:
        pages = ds.pages(book)
        assert [p.index for p in pages] == list(range(N_PAGES))
        assert all((p.width, p.height) == (W, H) for p in pages)


def test_annotations_parsed(ds):
    pages = list(ds.iter_pages())
    assert sum(len(p.text_boxes) for p in pages) > 0
    assert all(p.frames for p in pages)
    for p in pages:
        for t in p.text_boxes:
            assert isinstance(t.id, str) and len(t.id) == 8
            assert t.text  # Japanese text came through
            assert 0 <= t.xmin < t.xmax <= p.width
            assert 0 <= t.ymin < t.ymax <= p.height


def test_load_image(ds):
    page = next(ds.iter_pages())
    img = ds.load_image(page)
    assert img.shape == (page.height, page.width, 3)
    assert img.dtype == np.uint8


def test_keepout_mask(ds):
    page = next(p for p in ds.iter_pages() if p.text_boxes)
    margin = 16
    mask = keepout_mask(page, margin)
    assert mask.shape == (page.height, page.width)
    for t in page.text_boxes:
        assert (mask[t.ymin:t.ymax, t.xmin:t.xmax] == 255).all()
        # The margin is covered too (clipped to the page)
        y0, x0 = max(0, t.ymin - margin), max(0, t.xmin - margin)
        assert mask[y0, x0] == 255


def test_keepout_mask_clips_at_edges():
    from src.data.manga109 import Page, TextBox
    page = Page(book="b", index=0, width=50, height=40, image_path="",
                text_boxes=[TextBox(id="1", xmin=0, ymin=0, xmax=10, ymax=10, text="あ")])
    mask = keepout_mask(page, margin=16)
    assert mask.shape == (40, 50)
    assert (mask[:26, :26] == 255).all() and mask[30, 30] == 0


def test_missing_root_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="mock_manga109"):
        Manga109(tmp_path)


def test_split_books():
    books = [f"Book{i:03d}" for i in range(109)]
    s1 = split_books(books, seed=0)
    s2 = split_books(list(reversed(books)), seed=0)
    assert s1 == s2  # deterministic and independent of input order
    train, val, test = map(set, (s1["train"], s1["val"], s1["test"]))
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(books)
    assert split_books(books, seed=1) != s1


def test_split_small_dataset_nonempty():
    s = split_books(["a", "b", "c"], seed=0)
    assert all(len(v) == 1 for v in s.values())


def test_boxes_clipped_to_page():
    from src.data.manga109 import _box_kwargs
    d = {"@id": "1", "@xmin": -3, "@ymin": -1, "@xmax": 1655, "@ymax": 1172}
    k = _box_kwargs(d, width=1654, height=1170)
    assert (k["xmin"], k["ymin"], k["xmax"], k["ymax"]) == (0, 0, 1654, 1170)


def test_pages_with_missing_images_are_skipped(tmp_path):
    # Real Manga109 lists one more page per book in the XML than exists in images/.
    generate(tmp_path, n_books=1, n_pages=3, seed=0, width=W, height=H)
    (tmp_path / "images" / "MockBook00" / "002.jpg").unlink()
    ds = Manga109(tmp_path)
    assert [p.index for p in ds.pages("MockBook00")] == [0, 1]
    assert [p.index for p in ds.pages("MockBook00", skip_missing_images=False)] == [0, 1, 2]
